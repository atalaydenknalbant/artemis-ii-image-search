"""Convert the pinned Jina Text Small weights for the browser query encoder."""
import argparse
import json
from pathlib import Path

import numpy as np

from export_reranker import convert_weights, export_graph


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--graph",type=Path,help="Also build the FP16 ONNX graph.")
    parser.add_argument("--graph-only",action="store_true",help="Reuse already converted weights.")
    args=parser.parse_args()
    if args.graph_only and not args.graph:
        parser.error("--graph-only requires --graph")
    weights=args.directory/"model.safetensors"
    target=args.directory/"onnx"
    target.mkdir(exist_ok=True)
    if args.graph:
        config=json.loads((args.directory/"config.json").read_bytes())
        with np.load(Path(__file__).with_name("negation-probe.npz")) as fitted:
            probe=(fitted["detector_direction"], int(fitted["detector_layer"]), float(fitted["detector_threshold"]),
                   fitted["scope_layers"], fitted["scope_kernel"], fitted["scope_bias"])
        export_graph(weights,config,args.graph,text_encoder=True,negation=probe)
    if not args.graph_only:
        convert_weights(weights,target/"model_fp16.onnx_data",embedding_key="embed_tokens.weight")
