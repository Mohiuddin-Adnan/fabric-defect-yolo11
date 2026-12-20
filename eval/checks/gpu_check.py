import time, statistics as st, numpy as np, torch, json
from ultralytics import YOLO
W=r"D:/Local Disk (B)/Thesis/Claude_Modified_YOLOv11s/runs_v3/R4_v11s_640_full/weights/best.pt"
m=YOLO(W); img=np.random.randint(0,255,(640,640,3),dtype=np.uint8)
t=time.time(); m.predict(img,imgsz=640,device=0,verbose=False); first=time.time()-t
for _ in range(10): m.predict(img,imgsz=640,device=0,verbose=False)
ts=[]
for _ in range(50):
    t=time.time(); m.predict(img,imgsz=640,device=0,verbose=False); torch.cuda.synchronize(); ts.append((time.time()-t)*1000)
print(json.dumps({"first_call_s":round(first,1),"p50_ms":round(st.median(ts),2),"p95_ms":round(sorted(ts)[47],2)}))
