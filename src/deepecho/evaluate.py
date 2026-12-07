"""Evaluate a saved checkpoint on a held-out ImageFolder split."""
import argparse, json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",required=True); p.add_argument("--checkpoint",required=True); p.add_argument("--split",default="test"); p.add_argument("--output-dir",default="reports"); p.add_argument("--batch-size",type=int,default=32); p.add_argument("--workers",type=int,default=2); a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False); classes=ck["classes"]; size=ck["image_size"]
    tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),transforms.Normalize(ck["mean"],ck["std"])])
    ds=datasets.ImageFolder(Path(a.data_dir)/a.split,transform=tf)
    if ds.classes!=classes: raise ValueError(f"Class mismatch: {ds.classes} != {classes}")
    dl=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.workers)
    model=models.resnet18(weights=None); model.fc=nn.Linear(model.fc.in_features,len(classes)); model.load_state_dict(ck["state_dict"]); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device).eval()
    ys=[]; ps=[]
    with torch.no_grad():
        for x,y in dl: ps.extend(model(x.to(device)).argmax(1).cpu().tolist()); ys.extend(y.tolist())
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    report=classification_report(ys,ps,target_names=classes,output_dict=True,zero_division=0)
    metrics={"accuracy":accuracy_score(ys,ps),"macro_f1":f1_score(ys,ps,average="macro"),"classification_report":report,"confusion_matrix":confusion_matrix(ys,ps).tolist(),"classes":classes,"n_test":len(ys)}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    plt.figure(figsize=(9,8)); plt.imshow(metrics["confusion_matrix"]); plt.xticks(range(len(classes)),classes,rotation=45,ha="right"); plt.yticks(range(len(classes)),classes); plt.colorbar(); plt.tight_layout(); plt.savefig(out/"confusion_matrix.png",dpi=160)
    print(json.dumps({k:metrics[k] for k in ("accuracy","macro_f1","n_test","classes")},indent=2)); print("Full report:",out/"metrics.json")
if __name__=="__main__": main()
