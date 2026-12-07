"""Export trained ResNet18 checkpoint to ONNX."""
import argparse, torch
from torch import nn
from torchvision import models

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True); p.add_argument("--output",required=True); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False); model=models.resnet18(weights=None); model.fc=nn.Linear(model.fc.in_features,len(ck["classes"])); model.load_state_dict(ck["state_dict"]); model.eval()
    x=torch.randn(1,3,ck["image_size"],ck["image_size"])
    torch.onnx.export(model,x,a.output,input_names=["image"],output_names=["logits"],dynamic_axes={"image":{0:"batch"},"logits":{0:"batch"}},opset_version=17)
    print("Exported:",a.output)
if __name__=="__main__": main()
