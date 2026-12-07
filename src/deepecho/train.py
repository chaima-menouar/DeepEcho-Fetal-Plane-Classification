"""Train a ResNet18 classifier from train/val ImageFolder splits."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",required=True); p.add_argument("--output-dir",default="artifacts")
    p.add_argument("--epochs",type=int,default=30); p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--image-size",type=int,default=224); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--lr",type=float,default=1e-4); p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean=(0.485,0.456,0.406); std=(0.229,0.224,0.225)
    train_tf=transforms.Compose([transforms.Resize((a.image_size,a.image_size)),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize(mean,std)])
    eval_tf=transforms.Compose([transforms.Resize((a.image_size,a.image_size)),transforms.ToTensor(),transforms.Normalize(mean,std)])
    root=Path(a.data_dir); tr=datasets.ImageFolder(root/"train",transform=train_tf); va=datasets.ImageFolder(root/"val",transform=eval_tf)
    if tr.classes!=va.classes: raise ValueError("Train/val classes differ")
    train=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=a.workers,pin_memory=device.type=="cuda")
    val=DataLoader(va,batch_size=a.batch_size,shuffle=False,num_workers=a.workers,pin_memory=device.type=="cuda")
    model=models.resnet18(weights=models.ResNet18_Weights.DEFAULT); model.fc=nn.Linear(model.fc.in_features,len(tr.classes)); model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr); loss_fn=nn.CrossEntropyLoss()
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); best=0.; history=[]
    for epoch in range(1,a.epochs+1):
        model.train(); total=correct=loss_sum=0
        for x,y in tqdm(train,desc=f"Epoch {epoch}/{a.epochs}"):
            x,y=x.to(device),y.to(device); opt.zero_grad(); logits=model(x); loss=loss_fn(logits,y); loss.backward(); opt.step()
            loss_sum+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); total+=len(y)
        model.eval(); vc=vt=vl=0
        with torch.no_grad():
            for x,y in val:
                x,y=x.to(device),y.to(device); z=model(x); vl+=loss_fn(z,y).item()*len(y); vc+=(z.argmax(1)==y).sum().item(); vt+=len(y)
        row={"epoch":epoch,"train_loss":loss_sum/total,"train_accuracy":correct/total,"val_loss":vl/vt,"val_accuracy":vc/vt}; history.append(row); print(row)
        if row["val_accuracy"]>best:
            best=row["val_accuracy"]; torch.save({"state_dict":model.state_dict(),"classes":tr.classes,"image_size":a.image_size,"mean":mean,"std":std,"best_val_accuracy":best},out/"best.pt")
    (out/"history.json").write_text(json.dumps(history,indent=2))
    print(f"Best validation accuracy: {best:.4f}; checkpoint: {out/'best.pt'}; device={device}")
if __name__=="__main__": main()
