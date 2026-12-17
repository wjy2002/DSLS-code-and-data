"""Readonly source adapters. Cycles and bytes are simulation parameters, not measurements."""
import csv,json,datetime,hashlib
from pathlib import Path
import numpy as np

def taxi(paths,reference=None):
    tracks=[];raw=[]
    for path in paths:
        rows=[]
        with open(path) as f:
            for r in csv.reader(f):
                try:
                    ts=datetime.datetime.strptime(r[1].strip(),'%Y-%m-%d %H:%M:%S').replace(tzinfo=datetime.timezone.utc).timestamp()
                    rows.append((ts,float(r[2]),float(r[3])))
                except (ValueError,IndexError):continue
        rows=sorted(set(rows))
        if len(rows)<2:raise ValueError('Insufficient trajectory points')
        raw.append(np.asarray(rows))
    lon,lat=reference if reference else (raw[0][0,1],raw[0][0,2])
    time0=min(a[0,0] for a in raw)
    for a in raw:
        tracks.append((a[:,0]-time0,(a[:,1]-lon)*111320*np.cos(np.deg2rad(lat)),(a[:,2]-lat)*110540))
    return tracks

def alibaba(path,trace_id):
    rows={}
    with open(path,newline='') as f:
        for row in csv.DictReader(f):
            if row['traceid']==trace_id:rows[row['rpc_id']]=row
    if not rows:raise ValueError('Trace id not found')
    ids=sorted(rows);index={rpc:i for i,rpc in enumerate(ids)};edges=[]
    for rpc in ids:
        parent=rpc.rsplit('.',1)[0]
        while parent not in index and '.' in parent:parent=parent.rsplit('.',1)[0]
        if parent in index and parent!=rpc:edges.append([index[parent],index[rpc]])
    return dict(nodes=len(ids),edges=edges,provenance=dict(dataset=str(path),trace_id=trace_id,
        measured_fields=['RPC identifiers and parent-child topology'],generated_fields=['CPU cycles','external bytes','edge bytes','output bytes'],
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()))
