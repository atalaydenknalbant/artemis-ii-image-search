"""Export the pinned NVIDIA photo reranker as independently loadable FP16 ONNX stages."""
import json
from pathlib import Path
import tempfile
from urllib.parse import quote

import numpy as np
from onnx import TensorProto as T, helper as H, numpy_helper as N

from export_reranker import tensor_layout
from public_assets import SPECS, cached_download, model_dir


class Graph:
    def __init__(self, checkpoint, layout, offset, folder, name):
        self.checkpoint, self.layout, self.offset = checkpoint, layout, offset
        self.name = name
        self.nodes, self.initializers, self.constants = [], [], {}
        self.file = folder / (name + ".bin")
        self.output = self.file.open("wb")

    def constant(self, value, dtype=np.int64):
        arr = np.asarray(value, dtype=dtype)
        key = (arr.dtype.str, arr.shape, arr.tobytes())
        if key not in self.constants:
            name = f"c{len(self.constants)}"
            self.constants[key] = name
            self.initializers.append(N.from_array(arr, name))
        return self.constants[key]

    def op(self, kind, *args, **kwargs):
        name = f"x{len(self.nodes)}"
        self.nodes.append(H.make_node(kind, list(args), [name], name=name, **kwargs))
        return name

    def weight(self, key, transpose=False):
        info = self.layout[key]
        if info["dtype"] not in {"BF16", "F32"}:
            raise ValueError(f"Unexpected precision for {key}")
        start, end = info["data_offsets"]
        source = np.memmap(self.checkpoint, dtype="<u2" if info["dtype"] == "BF16" else "<f4", mode="r", offset=self.offset+start,
                           shape=tuple(info["shape"]))
        if transpose:
            source = source.reshape(source.shape[0], -1).T
        offset = self.output.tell()
        for block in np.array_split(source, max(1, source.nbytes // (4*1024**2))):
            if info["dtype"] == "BF16":
                block = (block.astype("<u4") << 16).view("<f4")
            self.output.write(block.astype("<f2").tobytes())
        tensor = T(name=key, data_type=T.FLOAT16, dims=source.shape, data_location=T.EXTERNAL)
        for k, v in {"location": self.file.name, "offset": offset, "length": source.size*2}.items():
            tensor.external_data.add(key=k, value=str(v))
        self.initializers.append(tensor)
        return key

    def cast(self, x, dtype):
        return self.op("Cast", x, to=dtype)

    def reshape(self, x, shape):
        return self.op("Reshape", x, self.constant(shape))

    def cut(self, x, a, b, axis=-1):
        return self.op("Slice", x, self.constant([a]), self.constant([b]), self.constant([axis]))

    def add(self, a, b):
        return self.op("Add", a, b)

    def mul(self, a, b):
        return self.op("Mul", a, b)

    def lin(self, x, key, *, fp32=False):
        weight = self.weight(key+".weight", True)
        if fp32:
            result = self.op("MatMul", self.cast(x, T.FLOAT), self.cast(weight, T.FLOAT))
            return self.cast(result, T.FLOAT16)
        return self.op("MatMul", x, weight)

    def norm(self, x, key):
        f = self.cast(x, T.FLOAT)
        var = self.op("ReduceMean", self.mul(f, f), self.constant([-1]), keepdims=1)
        den = self.op("Sqrt", self.add(var, self.constant(1e-5, np.float32)))
        return self.mul(self.cast(self.op("Div", f, den), T.FLOAT16), self.weight(key+".weight"))

    def heads(self, x, n, dim):
        return self.op("Transpose", self.reshape(x, [-1,n,dim]), perm=[1,0,2])

    def rotate(self, x, dim):
        rot = self.op("Concat", self.op("Neg", self.cut(x, dim//2, dim)), self.cut(x, 0, dim//2), axis=-1)
        return self.add(self.mul(x, "cos"), self.mul(rot, "sin"))

    def attention(self, q, k, v, dim, size):
        logits = self.mul(self.op("MatMul", q, self.op("Transpose", k, perm=[0,2,1])),
                          self.constant(dim**-.5, np.float16))
        probs = self.cast(self.op("Softmax", self.cast(logits,T.FLOAT), axis=-1), T.FLOAT16)
        return self.reshape(self.op("Transpose",self.op("MatMul", probs,v),perm=[1,0,2]),[-1,size])

    def save(self, output, inputs, shape, dtype=T.FLOAT16):
        self.output.close()
        self.nodes.append(H.make_node("Identity", [output], ["output"]))
        graph = H.make_graph(self.nodes, self.name, [H.make_tensor_value_info(*item) for item in inputs],
                             [H.make_tensor_value_info("output", dtype, shape)], self.initializers)
        model = H.make_model(graph, opset_imports=[H.make_opsetid("",20)], producer_name="Artemis image search")
        model.ir_version = 9
        self.file.with_suffix(".onnx").write_bytes(model.SerializeToString())


def swiglu(g, x, prefix, *, fp32_down=False):
    gate = g.lin(x, prefix+"gate_proj")
    activated = g.mul(g.mul(gate, g.op("Sigmoid",gate)), g.lin(x,prefix+"up_proj"))
    return g.lin(activated,prefix+"down_proj",fp32=fp32_down)


def vision(g, start, stop):
    prefix = "model.vision_tower."
    first = start == 0
    x = g.norm(g.lin("pixels",prefix+"patch_conv"),prefix+"ln_pre") if first else "hidden"
    for i in range(start,stop):
        p = f"{prefix}transformer.layers.{i}."
        h = g.norm(x,p+"attention_norm")
        q,k,v = (g.heads(g.lin(h,p+"attention."+n+"_proj"),16,64) for n in ("q","k","v"))
        a = g.attention(g.rotate(q,64),g.rotate(k,64),v,64,1024)
        x = g.add(x,g.lin(a,p+"attention.o_proj"))
        x = g.add(x,swiglu(g,g.norm(x,p+"ffn_norm"),p+"feed_forward."))
    inputs = [("pixels" if first else "hidden",T.FLOAT16,["patches",588 if first else 1024]),
              ("cos",T.FLOAT16,[1,"patches",64]),("sin",T.FLOAT16,[1,"patches",64])]
    if stop == 24:
        p = "model.multi_modal_projector."
        grouped = g.op("Gather",g.norm(x,p+"norm"),"merge",axis=0)
        x = g.reshape(g.op("Transpose",grouped,perm=[0,2,1]),[-1,4096])
        x = g.lin(x,p+"patch_merger.merging_layer")
        x = g.lin(g.op("Gelu",g.lin(x,p+"linear_1")),p+"linear_2")
        inputs.append(("merge",T.INT32,["image_tokens",4]))
    g.save(x,inputs,["image_tokens",2048] if stop==24 else ["patches",1024])


def words(g):
    w = g.weight("model.language_model.embed_tokens.weight")
    fused = g.op("Concat","image",g.op("Gather",w,"text_ids"),axis=0)
    x = g.op("Gather",fused,"order",axis=0)
    g.save(x,[("image",T.FLOAT16,["image_tokens",2048]),("text_ids",T.INT32,["text_tokens"]),
              ("order",T.INT32,["tokens"])],["tokens",2048])


def decoder(g, start, stop):
    def repeat(x):
        x = g.op("Unsqueeze",x,g.constant([1]))
        return g.reshape(g.op("Tile",x,g.constant([1,3,1,1])),[24,-1,128])
    prefix = "model.language_model."
    x = "hidden"
    for i in range(start,stop):
        p = f"{prefix}layers.{i}."
        h = g.norm(x,p+"input_layernorm")
        q,k,v = (g.heads(g.lin(h,p+"self_attn."+name+"_proj"),heads,128)
                 for name,heads in (("q",24),("k",8),("v",8)))
        a = g.attention(g.rotate(q,128),repeat(g.rotate(k,128)),repeat(v),128,3072)
        x = g.add(x,g.lin(a,p+"self_attn.o_proj"))
        # WebGPU FP16 in the final feedforward projection shifts the raw relevance logits.
        x = g.add(x,swiglu(g,g.norm(x,p+"post_attention_layernorm"),p+"mlp.",fp32_down=i==15))
    inputs = [("hidden",T.FLOAT16,["tokens",2048]),("cos",T.FLOAT16,[1,"tokens",128]),
              ("sin",T.FLOAT16,[1,"tokens",128])]
    if stop == 16:
        hidden = g.cast(g.norm(x,prefix+"norm"),T.FLOAT)
        pooled = g.op("ReduceMean",hidden,g.constant([0]),keepdims=1)
        w = g.cast(g.weight("language_model.score.weight", True),T.FLOAT)
        g.save(g.op("MatMul",pooled,w),inputs,[1,1],T.FLOAT)
    else:
        g.save(x,inputs,["tokens",2048])


def main():
    spec = SPECS["nemotron"]
    checkpoint = model_dir("nemotron")
    for name, asset in spec["files"].items():
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{quote(name)}"
        algorithm = "sha256" if len(asset["hash"]) == 64 else "git-blob"
        cached_download(checkpoint / name, url, asset["size"], asset["hash"], algorithm)
    source = checkpoint / "model-00001-of-00001.safetensors"
    target = checkpoint / "webgpu"
    target.mkdir(exist_ok=True)
    layout, offset = tensor_layout(source)
    stages = [("vision0",vision,0,12),("vision1",vision,12,24),("words",words),
              ("decoder0",decoder,0,8),("decoder1",decoder,8,16)]
    with tempfile.TemporaryDirectory(dir=target) as build:
        folder = Path(build)
        for name, fn, *args in stages:
            print(f"Exporting {name}", flush=True)
            fn(Graph(source,layout,offset,folder,name),*args)
        assets = {p.name:p.stat().st_size for p in folder.iterdir()}
        for path in folder.iterdir():
            path.replace(target/path.name)
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps({"format":2,"revision":spec["revision"],"files":assets}),encoding="utf8")
        manifest.replace(target / "manifest.json")
    print(target)


if __name__ == "__main__":
    main()
