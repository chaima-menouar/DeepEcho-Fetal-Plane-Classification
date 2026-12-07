"""Compare ONNX Runtime logits against the PyTorch checkpoint."""
import argparse, numpy as np, torch, onnxruntime as ort
from torch import nn
from torchvision import models

def main():
    p=argparse.ArgumentParser(); p.add_argument("--onnx",required=True); p.add_argument("--checkpoint",required=True); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False); m=models.resnet18(weights=None); m.fc=nn.Linear(m.fc.in_features,len(ck["classes"])); m.load_state_dict(ck["state_dict"]); m.eval()
    x=np.random.default_rng(42).normal(size=(2,3,ck["image_size"],ck["image_size"])).astype("float32")
    with torch.no_grad(): ref=m(torch.from_numpy(x)).numpy()
    sess=ort.InferenceSession(a.onnx,providers=["CPUExecutionProvider"]); got=sess.run(None,{"image":x})[0]
    err=float(np.max(np.abs(ref-got))); print("max_abs_error:",err); assert np.allclose(ref,got,rtol=1e-3,atol=1e-4),"ONNX parity check failed"
if __name__=="__main__": main()
