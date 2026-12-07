"""Convert the pinned Jina Text Small weights for the browser query encoder."""
import argparse
import json
from pathlib import Path

from export_reranker import convert_weights, export_graph


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--graph",type=Path,help="Also build the FP16 ONNX graph.")
    args=parser.parse_args()
    weights=args.directory/"model.safetensors"
    target=args.directory/"onnx"
    target.mkdir(exist_ok=True)
    if args.graph:
        config=json.loads((args.directory/"config.json").read_bytes())
        export_graph(weights,config,args.graph,text_encoder=True)
    convert_weights(weights,target/"model_fp16.onnx_data",embedding_key="embed_tokens.weight")
