"""Generate the FP16 listwise ONNX graph and its external weights from pinned v3.5 weights."""
import json
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import numpy as np

from public_assets import HERE, model_dir


def tensor_layout(source):
    with source.open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        tensors = json.loads(f.read(length))
    tensors.pop("__metadata__",None)
    return tensors, 8+length


def convert_weights(source, destination, embedding_key="model.embed_tokens.weight"):
    layout, base = tensor_layout(source)
    with NamedTemporaryFile(dir=destination.parent,delete=False) as temporary:
        temp = Path(temporary.name)
    try:
        with temp.open("wb") as out:
            for key, info in sorted(layout.items(),key=lambda item:item[1]["data_offsets"][0]):
                start,end=info["data_offsets"]
                if info["dtype"]!="BF16" or out.tell()!=start:
                    raise ValueError("Unexpected tensor layout")
                raw=np.memmap(source,dtype="<u2",mode="r",offset=base+start,shape=tuple(info["shape"]))
                if raw.ndim==2 and key!=embedding_key:
                    raw=raw.T
                for block in np.array_split(raw,max(1,raw.nbytes//(8*1024**2))):
                    floating=(block.astype("<u4")<<16).view("<f4")
                    out.write(floating.astype("<f2").tobytes())
                if out.tell()!=end: raise ValueError("Unexpected tensor size")
        os.replace(temp,destination)
    finally:
        temp.unlink(missing_ok=True)


def export_graph(source,config,path,*,text_encoder=False,negation=None):
    import onnx
    from onnx import TensorProto as T, helper as H, numpy_helper as N
    layout,_=tensor_layout(source)
    prefix="" if text_encoder else "model."
    embedding_key=prefix+"embed_tokens.weight"
    weights_file="model_fp16.onnx_data" if text_encoder else "weights.bin"
    nodes,constants,cache=[],[],{}
    def constant(value,dtype=np.int64):
        arr=np.asarray(value,dtype=dtype)
        key=(arr.dtype.str,arr.shape,arr.tobytes())
        if key not in cache:
            name="c"+str(len(cache));cache[key]=name
            constants.append(N.from_array(arr,name))
        return cache[key]
    def op(kind,*args,**attrs):
        name="v"+str(len(nodes))
        nodes.append(H.make_node(kind,list(args),[name],name=name,**attrs))
        return name
    def weight(key):
        info=layout[key];dims=info["shape"]
        if len(dims)==2 and key!=embedding_key:dims=dims[::-1]
        start,end=info["data_offsets"]
        t=T();t.name=key;t.data_type=T.FLOAT16;t.dims.extend(dims);t.data_location=T.EXTERNAL
        for k,v in dict(location=weights_file,offset=str(start),length=str(end-start)).items():
            e=t.external_data.add();e.key=k;e.value=v
        constants.append(t)
        return key
    def cast(x,to):return op("Cast",x,to=to)
    if negation is not None:
        if not text_encoder:
            raise ValueError("The negation probes require the query encoder")
        direction, detector_layer, detector_threshold, scope_layers, kernel, bias = negation
        layer_count, width = len(config["layer_types"]), config["hidden_size"]
        if (direction.shape != (width,) or not np.isclose(np.linalg.norm(direction), 1, atol=1e-4)
                or not 0 <= detector_layer < layer_count or not np.isfinite(detector_threshold)
                or not len(scope_layers) or sorted(set(scope_layers)) != list(scope_layers)
                or not all(0 <= i < layer_count for i in scope_layers)
                or kernel.shape != (len(scope_layers), width, 3) or bias.shape != (3,)
                or not np.isfinite(kernel).all() or not np.isfinite(bias).all()):
            raise ValueError("The negation probes do not match the query encoder")
        scope_kernels = dict(zip(scope_layers, kernel))
        scope_logits = constant(bias,np.float32)
    def unit(x):
        x=cast(x,T.FLOAT)
        magnitude=op("Sqrt",op("ReduceSum",op("Mul",x,x),constant([-1]),keepdims=1))
        return op("Div",x,magnitude)
    def rms(x,key):
        f=cast(x,T.FLOAT)
        mean=op("ReduceMean",op("Mul",f,f),constant([-1]),keepdims=1)
        den=op("Sqrt",op("Add",mean,constant(config["rms_norm_eps"],np.float32)))
        return op("Mul",cast(op("Div",f,den),T.FLOAT16),weight(key))
    def linear(x,key):return op("MatMul",x,weight(key))
    def heads(x,n):return op("Transpose",op("Reshape",x,constant([1,-1,n,128])),perm=[0,2,1,3])
    def repeat_kv(x):
        return op("Reshape",op("Tile",op("Unsqueeze",x,constant([2])),constant([1,1,2,1,1])),constant([1,16,-1,128]))
    length=op("Gather",op("Shape","input_ids"),constant(1),axis=0)
    positions=op("Range",constant(0),length,constant(1))
    diff=op("Sub",op("Unsqueeze",positions,constant([1])),op("Unsqueeze",positions,constant([0])))
    causal=op("GreaterOrEqual",diff,constant(0))
    if text_encoder:
        causal=op("And",causal,op("Equal","attention_mask",constant(1)))
        local=causal
    else:
        local=op("And",causal,op("Less",diff,constant(config["sliding_window"])))
    masks={kind:op("Where",mask,constant(0,np.float16),constant(-10000,np.float16))
           for kind,mask in (("full_attention",causal),("sliding_attention",local))}
    theta=config["rope_parameters"]["rope_theta"] if text_encoder else config["rope_theta"]
    inv=theta**(-np.arange(0,128,2,dtype=np.float32)/128)
    angle=op("Mul",op("Unsqueeze",cast(positions,T.FLOAT),constant([1])),constant(np.tile(inv,2),np.float32))
    cs=cast(op("Cos",angle),T.FLOAT16);sn=cast(op("Sin",angle),T.FLOAT16)
    def rotate(x):
        def cut(start,end):return op("Slice",x,constant([start]),constant([end]),constant([-1]))
        rot=op("Concat",op("Neg",cut(64,128)),cut(0,64),axis=-1)
        return op("Add",op("Mul",x,cs),op("Mul",rot,sn))
    x=op("Gather",weight(embedding_key),"input_ids",axis=0)
    for i,kind in enumerate(config["layer_types"]):
        layer=f"{prefix}layers.{i}.";att=layer+"self_attn."
        norm=rms(x,layer+"input_layernorm.weight")
        q=rotate(rms(heads(linear(norm,att+"q_proj.weight"),16),att+"q_norm.weight"))
        k=repeat_kv(rotate(rms(heads(linear(norm,att+"k_proj.weight"),8),att+"k_norm.weight")))
        v=repeat_kv(heads(linear(norm,att+"v_proj.weight"),8))
        logits=op("Mul",op("MatMul",q,op("Transpose",k,perm=[0,1,3,2])),constant(128**-.5,np.float16))
        probs=op("Softmax",cast(op("Add",logits,masks[kind]),T.FLOAT),axis=-1)
        ctxt=op("MatMul",cast(probs,T.FLOAT16),v)
        merged=op("Reshape",op("Transpose",ctxt,perm=[0,2,1,3]),constant([1,-1,2048]))
        x=op("Add",x,linear(merged,att+"o_proj.weight"))
        norm=rms(x,layer+"post_attention_layernorm.weight")
        gate=linear(norm,layer+"mlp.gate_proj.weight")
        up=linear(norm,layer+"mlp.up_proj.weight")
        x=op("Add",x,linear(op("Mul",op("Mul",gate,op("Sigmoid",gate)),up),layer+"mlp.down_proj.weight"))
        if negation is not None and i==detector_layer:
            final=unit(op("Gather",x,constant([-1]),axis=1))
            margin=op("ReduceSum",op("Mul",final,constant(direction,np.float32)),constant([0,1,2]),keepdims=0)
            nodes.append(H.make_node("Sub",[margin,constant(detector_threshold,np.float32)],["negation_score"]))
        if negation is not None and i in scope_kernels:
            scope_logits=op("Add",scope_logits,op("MatMul",unit(x),constant(scope_kernels[i],np.float32)))
    if text_encoder:
        hidden=cast(rms(x,prefix+"norm.weight"),T.FLOAT)
        nodes.append(H.make_node("Identity",[hidden],["last_hidden_state"]))
        inputs=[H.make_tensor_value_info("input_ids",T.INT64,[1,"tokens"]),
                H.make_tensor_value_info("attention_mask",T.INT64,[1,"tokens"])]
        outputs=[H.make_tensor_value_info("last_hidden_state",T.FLOAT,[1,"tokens",config["hidden_size"]])]
        if negation is not None:
            nodes.append(H.make_node("Identity",[scope_logits],["scope_logits"]))
            outputs.append(H.make_tensor_value_info("negation_score",T.FLOAT,[]))
            outputs.append(H.make_tensor_value_info("scope_logits",T.FLOAT,[1,"tokens",3]))
        graph=H.make_graph(nodes,"JinaTextSmall",inputs,outputs,constants)
        graph_model=H.make_model(graph,opset_imports=[H.make_opsetid("",18)],producer_name="Artemis image search")
        graph_model.ir_version=9
        path.write_bytes(graph_model.SerializeToString())
        return
    # Gather only passage and query markers; the LM vocabulary head is unused.
    hidden=op("Squeeze",rms(x,"model.norm.weight"),constant([0]))
    marked=op("Gather",hidden,"marker_positions",axis=0)
    projected=cast(linear(op("Relu",linear(marked,"projector.0.weight")),"projector.2.weight"),T.FLOAT)
    normalized=op("Div",projected,op("Sqrt",op("ReduceSum",op("Mul",projected,projected),constant([-1]),keepdims=1)))
    query=op("Gather",normalized,constant([-1]),axis=0)
    docs=op("Slice",normalized,constant([0]),constant([-1]),constant([0]))
    scores=op("ReduceSum",op("Mul",docs,query),constant([-1]),keepdims=0)
    nodes.append(H.make_node("Identity",[scores],["scores"]))
    graph=H.make_graph(nodes,"JinaRerankerV35",[H.make_tensor_value_info("input_ids",T.INT64,[1,"tokens"]),
        H.make_tensor_value_info("marker_positions",T.INT64,["markers"])],[H.make_tensor_value_info("scores",T.FLOAT,["documents"])],constants)
    model=H.make_model(graph,opset_imports=[H.make_opsetid("",18)],producer_name="Artemis image search")
    model.ir_version=9
    path.write_bytes(model.SerializeToString())


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path)
    parser.add_argument("--graph",action="store_true")
    args=parser.parse_args()
    directory=args.source or model_dir("reranker35")
    source=directory/"model.safetensors"
    if args.graph:
        export_graph(source,json.loads((directory/"config.json").read_bytes()),HERE/"reranker35.onnx")
    convert_weights(source,directory/"weights.bin")
    (directory/"model.onnx").write_bytes((HERE/"reranker35.onnx").read_bytes())
