"""Export the pinned m0 photo reranker as independently loadable FP16 ONNX stages."""
import json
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
        if info["dtype"] != "BF16":
            raise ValueError(f"Unexpected precision for {key}")
        start, end = info["data_offsets"]
        source = np.memmap(self.checkpoint, dtype="<u2", mode="r", offset=self.offset+start,
                           shape=tuple(info["shape"]))
        if transpose:
            source = source.reshape(source.shape[0], -1).T
        offset = self.output.tell()
        for block in np.array_split(source, max(1, source.nbytes // (4*1024**2))):
            self.output.write(((block.astype("<u4") << 16).view("<f4")).astype("<f2").tobytes())
        tensor = T(name=key, data_type=T.FLOAT16, dims=source.shape, data_location=T.EXTERNAL)
        for k, v in {"location": self.file.name, "offset": offset, "length": end-start}.items():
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

    def lin(self, x, key, bias=False):
        out = self.op("MatMul", x, self.weight(key+".weight", True))
        return self.add(out, self.weight(key+".bias")) if bias else out

    def norm(self, x, key, layer=False):
        f = self.cast(x, T.FLOAT)
        if layer:
            f = self.op("Sub", f, self.op("ReduceMean", f, self.constant([-1]), keepdims=1))
        var = self.op("ReduceMean", self.mul(f, f), self.constant([-1]), keepdims=1)
        out = self.mul(self.cast(self.op("Div", f, self.op("Sqrt", self.add(var, self.constant(1e-6, np.float32)))),
                                 T.FLOAT16), self.weight(key+".weight"))
        return self.add(out, self.weight(key+".bias")) if layer else out

    def heads(self, x, n, dim):
        return self.op("Transpose", self.reshape(x, [-1,n,dim]), perm=[1,0,2])

    def rotate(self, x, dim, vision):
        if vision:
            x = self.cast(x, T.FLOAT)
        rot = self.op("Concat", self.op("Neg", self.cut(x, dim//2, dim)), self.cut(x, 0, dim//2), axis=-1)
        y = self.add(self.mul(x, "cos"), self.mul(rot, "sin"))
        return self.cast(y, T.FLOAT16) if vision else y

    def attention(self, q, k, v, dim, size, causal=False):
        logits = self.mul(self.op("MatMul", q, self.op("Transpose", k, perm=[0,2,1])),
                          self.constant(dim**-.5, np.float16))
        if causal:
            logits = self.add(logits, "mask")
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


def vision(g, start, stop):
    first = start == 0
    x = g.lin("pixels","visual.patch_embed.proj") if first else "hidden"
    for i in range(start,stop):
        p = f"visual.blocks.{i}."
        projected = g.lin(g.norm(x,p+"norm1",True),p+"attn.qkv",True)
        q,k,v = (g.heads(g.cut(projected, part*1280, (part+1)*1280),16,80) for part in range(3))
        a = g.attention(g.rotate(q,80,True),g.rotate(k,80,True),v,80,1280)
        x = g.add(x,g.lin(a,p+"attn.proj",True))
        h = g.lin(g.norm(x,p+"norm2",True),p+"mlp.fc1",True)
        h = g.mul(h,g.op("Sigmoid",g.mul(h,g.constant(1.702,np.float16))))
        x = g.add(x,g.lin(h,p+"mlp.fc2",True))
    inputs = [("pixels" if first else "hidden",T.FLOAT16,["patches",1176 if first else 1280]),
              ("cos",T.FLOAT,[1,"patches",80]),("sin",T.FLOAT,[1,"patches",80])]
    if stop == 32:
        x = g.reshape(g.norm(x,"visual.merger.ln_q",True),[-1,5120])
        x = g.lin(g.op("Gelu",g.lin(x,"visual.merger.mlp.0",True)),"visual.merger.mlp.2",True)
    g.save(x,inputs,["image_tokens",1536] if stop==32 else ["patches",1280])


def words(g):
    w = g.weight("model.embed_tokens.weight")
    x = g.op("Concat",g.op("Gather",w,"before"),"image",g.op("Gather",w,"after"),axis=0)
    g.save(x,[("before",T.INT32,["prefix"]),("image",T.FLOAT16,["image_tokens",1536]),
              ("after",T.INT32,["suffix"])],["tokens",1536])


def decoder(g, start, stop):
    def repeat(x):
        x = g.op("Unsqueeze",x,g.constant([1]))
        return g.reshape(g.op("Tile",x,g.constant([1,6,1,1])),[12,-1,128])
    x = "hidden"
    for i in range(start,stop):
        p = f"model.layers.{i}."
        n = g.norm(x,p+"input_layernorm")
        q,k,v = (g.heads(g.lin(n,p+"self_attn."+name+"_proj",True), heads,128)
                 for name,heads in (("q",12),("k",2),("v",2)))
        a = g.attention(g.rotate(q,128,False),repeat(g.rotate(k,128,False)),repeat(v),128,1536,True)
        x = g.add(x,g.lin(a,p+"self_attn.o_proj"))
        n = g.norm(x,p+"post_attention_layernorm")
        h = g.lin(n,p+"mlp.gate_proj")
        x = g.add(x,g.lin(g.mul(g.mul(h,g.op("Sigmoid",h)),g.lin(n,p+"mlp.up_proj")),p+"mlp.down_proj"))
    inputs = [("hidden",T.FLOAT16,["tokens",1536]),("cos",T.FLOAT16,[1,"tokens",128]),
              ("sin",T.FLOAT16,[1,"tokens",128]),("mask",T.FLOAT16,[1,"tokens","tokens"])]
    if stop == 28:
        x = g.norm(g.op("Gather",x,g.constant([-1]),axis=0),"model.norm")
        logit = g.lin(g.op("Relu",g.lin(x,"score.0",True)),"score.2",True)
        g.save(g.op("Sigmoid",g.op("Sub",g.cast(logit,T.FLOAT),g.constant(2.65,np.float32))),inputs,[1,1],T.FLOAT)
    else:
        g.save(x,inputs,["tokens",1536])


def main():
    spec = SPECS["rerankerm0"]
    checkpoint = model_dir("rerankerm0")
    for name, asset in spec["files"].items():
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{quote(name)}"
        algorithm = "sha256" if len(asset["hash"]) == 64 else "git-blob"
        cached_download(checkpoint / name, url, asset["size"], asset["hash"], algorithm)
    source = checkpoint / "model.safetensors"
    target = checkpoint / "webgpu"
    target.mkdir(exist_ok=True)
    layout, offset = tensor_layout(source)
    stages = [("vision0",vision,0,16),("vision1",vision,16,32),("words",words)]
    stages += [(f"decoder{i//7}",decoder,i,i+7) for i in range(0,28,7)]
    with tempfile.TemporaryDirectory(dir=target) as build:
        folder = Path(build)
        for name, fn, *args in stages:
            print(f"Exporting {name}", flush=True)
            fn(Graph(source,layout,offset,folder,name),*args)
        assets = {p.name:p.stat().st_size for p in folder.iterdir()}
        for path in folder.iterdir():
            path.replace(target/path.name)
        (target/"manifest.json").write_text(json.dumps({"revision":spec["revision"],"files":assets}),encoding="utf8")
    print(target)


if __name__ == "__main__":
    main()
