"""Local desktop face retrieval UI. Run with: python LeQuangTrung/app.py."""
from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
import io
from pathlib import Path
import threading
import uuid

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from PIL import Image
import uvicorn

from index import DB, QUERY, analyze, configure_device, connect, image_paths, jpeg, read_image, search
from index import main as build_index

app = FastAPI(title="Face Atlas")
index_lock = threading.Lock()
index_state = {"status": "idle", "current": 0, "total": 0, "faces": 0, "message": ""}


def index_progress(current, total, faces, message):
    with index_lock:
        index_state.update(current=current, total=total, faces=faces, message=message)


def rebuild_index():
    try:
        result = build_index(progress=index_progress)
    except (Exception, SystemExit) as exc:
        with index_lock:
            index_state.update(status="error", message=f"Index failed: {exc}")
    else:
        with index_lock:
            index_state.update(status="complete", current=result["images"],
                               total=result["images"], faces=result["faces"],
                               message=f"Indexed {result['faces']} faces from {result['images']} images.")


@app.get("/api/index")
def index_status():
    with index_lock:
        return dict(index_state)


@app.post("/api/index", status_code=202)
def start_index(background_tasks: BackgroundTasks):
    with index_lock:
        if index_state["status"] == "running":
            raise HTTPException(409, "Indexing is already running.")
        index_state.update(status="running", current=0, total=0, faces=0,
                           message="Scanning source images…")
        state = dict(index_state)
    background_tasks.add_task(rebuild_index)
    return state


def queries():
    return {hashlib.sha256(str(p.relative_to(QUERY)).encode()).hexdigest()[:24]: p
            for p in image_paths(QUERY)}


def query_path(query_id):
    path = queries().get(query_id)
    if path is None:
        raise HTTPException(404, "Query image no longer exists. Refresh the image list.")
    return path


@lru_cache(maxsize=4)
def query_faces(path, modified, size):
    return analyze(read_image(path))


def get_faces(path):
    stat = path.stat()
    return query_faces(str(path), stat.st_mtime_ns, stat.st_size)


@app.get("/api/queries")
def list_queries():
    count = 0
    if DB.exists():
        connection = connect()
        try:
            count = connection.execute("SELECT count(*) FROM faces").fetchone()[0]
        finally:
            connection.close()
    return {"queries": [{"id": key, "name": path.name} for key, path in queries().items()],
            "indexed_faces": count, "index_ready": DB.exists()}


@app.get("/api/queries/{query_id}/image")
def query_image(query_id: str):
    return Response(jpeg(read_image(query_path(query_id))), media_type="image/jpeg")


@app.get("/api/queries/{query_id}/faces")
def detect_query(query_id: str):
    path = query_path(query_id)
    try:
        faces = get_faces(path)
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc
    return [{"index": i, "bbox": f["bbox"],
             "crop": "data:image/jpeg;base64," + base64.b64encode(f["crop"]).decode()}
            for i, f in enumerate(faces)]


@app.post("/api/upload")
def upload(files: list[UploadFile]):
    added, errors = [], []
    QUERY.mkdir(parents=True, exist_ok=True)
    for file in files:
        try:
            content = file.file.read(30 * 1024 * 1024 + 1)
            if len(content) > 30 * 1024 * 1024:
                raise ValueError("Image exceeds 30 MB")
            image = read_image(io.BytesIO(content))
            name = Path(file.filename or "query").stem
            name = "".join(c for c in name if c.isalnum() or c in "-_ ")[:80] or "query"
            destination = QUERY / f"{name}-{uuid.uuid4().hex[:8]}.jpg"
            destination.write_bytes(jpeg(image))
            added.append(destination.name)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            errors.append(f"{file.filename}: {exc}")
        finally:
            file.file.close()
    return {"added": added, "errors": errors}


class Prediction(BaseModel):
    query_id: str
    face_index: int = Field(ge=0)
    limit: int = Field(default=10, ge=1, le=50)


@app.post("/api/predict")
def predict(request: Prediction):
    path = query_path(request.query_id)
    try:
        faces = get_faces(path)
        if request.face_index >= len(faces):
            raise HTTPException(400, "Select one detected face first.")
        return search(faces[request.face_index]["embedding"], request.limit)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/index/{kind}/{item_id}")
def indexed_image(kind: str, item_id: int):
    if kind not in ("crop", "original") or not DB.exists():
        raise HTTPException(404, "Image not found")
    table, column = ("faces", "crop") if kind == "crop" else ("sources", "original")
    connection = connect()
    try:
        row = connection.execute(f"SELECT {column} FROM {table} WHERE id=?", (item_id,)).fetchone()
    finally:
        connection.close()
    if row is None:
        raise HTTPException(404, "Image not found; refresh after rebuilding the index")
    return Response(row[0], media_type="image/jpeg", headers={"Cache-Control": "no-store"})


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Face Atlas — Image retrieval</title>
<style>
:root{font-family:Inter,ui-sans-serif,system-ui,sans-serif;color:#1e293b;background:#f4f7fb;color-scheme:light}
*{box-sizing:border-box}body{margin:0;min-width:1060px}button,input,select{font:inherit}button{cursor:pointer}
button:disabled{opacity:.35;cursor:default}button:focus-visible,select:focus-visible{outline:2px solid #2563eb;outline-offset:3px}
header{background:#ffffff;padding:25px 36px;display:flex;align-items:center;gap:20px;border-bottom:1px solid #dce3ed}
.brand{font-size:23px;font-weight:750;letter-spacing:-.8px}.brand span{color:#2563eb}.subtitle{color:#64748b;font-size:13px;margin-top:5px}
.tools{margin-left:auto;display:flex;gap:10px;align-items:center}.button:hover:not(:disabled){background:#eff6ff;border-color:#93b4f5}.button,select{background:#ffffff;border:1px solid #cbd5e1;border-radius:9px;color:#1e293b;padding:10px 15px}
.badge{color:#1d4ed8;font-size:12px;background:#eaf1ff;border:1px solid #c7d8ff;padding:8px 12px;border-radius:99px}
main{padding:26px 36px 110px}#status{min-height:28px;font-size:14px;color:#475569;margin:0 0 15px}#status.error,#indexStatus.error{color:#b91c1c}#indexStatus{font-size:14px;color:#1d4ed8;margin:0 0 12px}
.workspace{display:grid;grid-template-columns:minmax(400px, .95fr) 110px minmax(440px,1.15fr);min-height:650px;border:1px solid #dce3ed;border-radius:16px;background:#ffffff;overflow:hidden}
.panel{padding:24px;min-width:0}.eyebrow{font-size:11px;letter-spacing:2px;color:#42618f;font-weight:700}.panel h2{font-size:19px;margin:9px 0 6px}.hint{font-size:13px;color:#64748b;line-height:1.5;margin:0 0 18px}
#queryFrame{display:flex;align-items:center;justify-content:center;background:#eef2f7;border-radius:10px;min-height:300px;height:365px;overflow:hidden}
#imageWrap{position:relative;display:inline-block;line-height:0;max-width:100%;max-height:100%}#queryImage{max-width:100%;max-height:365px;width:auto;height:auto}
.box{position:absolute;border:2px solid #2563eb;background:#2563eb0a;border-radius:3px;padding:0;min-width:10px;min-height:10px}.box.selected{border:3px solid #047857;background:#0596691c}.box span{position:absolute;left:-2px;top:-20px;padding:3px 5px;font-size:11px;background:#2563eb;color:#ffffff;border-radius:3px;line-height:1}
.box.selected span{background:#047857}#faces{display:flex;gap:10px;overflow-x:auto;padding:12px 2px 8px;min-height:90px}
.face{flex:0 0 74px;padding:4px;background:#f1f5f9;border:2px solid transparent;border-radius:9px;color:#475569;font-size:11px}.face img{width:62px;height:62px;object-fit:cover;border-radius:4px;display:block;margin-bottom:4px}.face.selected{border-color:#047857;color:#047857;background:#ecfdf5}
.bridge{display:flex;align-items:center;justify-content:center;border-left:1px solid #dce3ed;border-right:1px solid #dce3ed;background:#f8fafc}
#predict{background:#2563eb;border:0;border-radius:13px;color:#ffffff;padding:18px 10px;font-weight:700;font-size:13px}#predict span{font-size:30px;display:block;margin-bottom:4px}
.resultHeading{display:flex;justify-content:space-between;align-items:center}.resultHeading select{padding:5px 8px;font-size:12px}
#results{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px;max-height:540px;overflow:auto;padding:3px}
.result{min-width:0;text-align:left;border:1px solid #dce3ed;border-radius:11px;background:#ffffff;padding:8px;color:#1e293b;position:relative}.result:hover,.result:focus{border-color:#2563eb;background:#eff6ff}.result img{display:block;width:100%;height:130px;object-fit:contain;background:#f1f5f9;border-radius:6px}.rank{position:absolute;top:13px;left:13px;background:#fffffff0;border-radius:5px;padding:3px 6px;font-size:11px}.filename{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:11px;margin:8px 0 4px}.score{font-size:12px;color:#2563eb}.empty{grid-column:1/-1;color:#64748b;text-align:center;padding:110px 20px;font-size:14px;line-height:1.7}
nav{position:fixed;bottom:0;left:0;right:0;background:#fffffff5;border-top:1px solid #dce3ed;display:flex;gap:12px;align-items:center;padding:16px 36px;z-index:5}#querySelect{max-width:450px;min-width:260px}#position{font-size:13px;color:#64748b;margin-left:auto}
#preview{position:fixed;z-index:20;pointer-events:none;right:28px;bottom:94px;width:min(660px,55vw);background:#fffffff5;border:1px solid #2563eb;border-radius:13px;padding:12px;box-shadow:0 15px 70px #1e293b26}#preview img{display:block;max-height:65vh;max-width:100%;margin:auto;object-fit:contain}#previewName{margin-top:10px;font-size:13px;color:#1e293b;overflow-wrap:anywhere}[hidden]{display:none!important}
</style></head><body>
<header><div><div class="brand">Face <span>Atlas</span></div><div class="subtitle">Find a face. Discover its photos.</div></div><div class="tools"><span class="badge" id="indexBadge">Loading index…</span><button class="button" id="index" title="Rebuild the entire source-image index">Index</button><button class="button" id="refresh">Refresh folders</button><button class="button" id="upload">＋ Add query images</button><input id="files" type="file" multiple hidden></div></header>
<main><p id="indexStatus" role="status" aria-live="polite" hidden></p><p id="status" role="status" aria-live="polite">Loading your images…</p><section class="workspace">
<div class="panel"><div class="eyebrow">01 / QUERY</div><h2 id="queryName">Your query image</h2><p class="hint">Select one face below or click its box in the image.</p><div id="queryFrame"><div id="imageWrap"><img id="queryImage" alt="Current query" hidden><div id="boxes"></div></div></div><div id="faces"></div><p class="hint" id="selection">Choose a face to enable prediction.</p></div>
<div class="bridge"><button id="predict" disabled><span>→</span>Predict</button></div>
<div class="panel"><div class="eyebrow">02 / MATCHES</div><div class="resultHeading"><h2>Similar faces</h2><select id="limit" aria-label="Number of results"><option value="5">Top 5</option><option value="10" selected>Top 10</option><option value="20">Top 20</option><option value="50">Top 50</option></select></div><p class="hint">Pause over a crop to see the full original image. Scores are cosine similarity.</p><div id="results"><div class="empty">Your matches will appear here<br>after you select a face and predict.</div></div></div>
</section></main>
<nav aria-label="Query navigation"><button class="button" id="previous">← Previous</button><select id="querySelect" aria-label="Query image"></select><button class="button" id="next">Next →</button><span id="position">0 / 0</span></nav>
<div id="preview" hidden><img id="previewImage" alt="Full original source image"><div id="previewName"></div></div>
<script>
const $=id=>document.getElementById(id);
let items=[],current=0,faces=[],selected=null,ready=false,busy=false,indexing=false,epoch=0;
function status(message,error=false){$('status').textContent=message;$('status').classList.toggle('error',error)}
async function api(url,options){const response=await fetch(url,options);if(!response.ok){let data;try{data=await response.json()}catch{data={detail:response.statusText}}throw new Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail))}return response.json()}
function controls(){const locked=busy||indexing;$('index').disabled=locked;$('index').textContent=indexing?'Indexing…':'Index'; $('predict').disabled=locked||selected===null||!ready;$('previous').disabled=locked||current<=0;$('next').disabled=locked||current>=items.length-1;$('querySelect').disabled=locked||!items.length;$('refresh').disabled=locked;$('upload').disabled=locked;$('limit').disabled=locked;document.querySelectorAll('.face,.box').forEach(b=>b.disabled=locked)}
function emptyResults(message='Select a face, then click Predict.'){const el=document.createElement('div');el.className='empty';el.textContent=message;hidePreview();$('results').replaceChildren(el)}
function selectFace(i){if(busy)return;selected=i;document.querySelectorAll('[data-face]').forEach(el=>el.classList.toggle('selected',Number(el.dataset.face)===i));$('selection').textContent=`Face ${i+1} selected. Ready to predict.`;emptyResults();controls()}
function drawFaces(){ $('faces').replaceChildren();$('boxes').replaceChildren();const image=$('queryImage');faces.forEach((face,i)=>{
 const button=document.createElement('button');button.className='face';button.dataset.face=i;button.setAttribute('aria-label',`Select face ${i+1}`);const crop=document.createElement('img');crop.src=face.crop;crop.alt=`Face ${i+1}`;button.append(crop,document.createTextNode(`Face ${i+1}`));button.onclick=()=>selectFace(i);$('faces').append(button);
 const box=document.createElement('button');box.className='box';box.dataset.face=i;box.setAttribute('aria-label',`Select face ${i+1} in query image`);const [x1,y1,x2,y2]=face.bbox;Object.assign(box.style,{left:`${100*x1/image.naturalWidth}%`,top:`${100*y1/image.naturalHeight}%`,width:`${100*(x2-x1)/image.naturalWidth}%`,height:`${100*(y2-y1)/image.naturalHeight}%`});const label=document.createElement('span');label.textContent=i+1;box.append(label);box.onclick=()=>selectFace(i);$('boxes').append(box);
 })}
async function loadQuery(){const ticket=++epoch;selected=null;faces=[];$('faces').replaceChildren();$('boxes').replaceChildren();emptyResults();$('selection').textContent='Choose a face to enable prediction.';$('querySelect').value=current;$('position').textContent=items.length?`${current+1} / ${items.length} images`:'0 / 0 images';
 if(!items.length){$('queryName').textContent='Add a query image';$('queryImage').hidden=true;status('Add images above or place them in query-image, then refresh.');controls();return}
 busy=true;controls();const item=items[current];$('queryName').textContent=item.name;status('Detecting faces… The first query loads the face models.');$('queryImage').hidden=true;
 try{const image=$('queryImage');const loaded=new Promise((resolve,reject)=>{image.onload=resolve;image.onerror=()=>reject(new Error('Could not load query image'))});image.src=`/api/queries/${item.id}/image?v=${Date.now()}`;const [detected]=await Promise.all([api(`/api/queries/${item.id}/faces`),loaded]);if(ticket!==epoch)return;faces=detected;image.hidden=false;drawFaces();status(faces.length?`${faces.length} face${faces.length===1?'':'s'} detected. Select one to search.`:'No faces detected in this image. Try another query.',!faces.length);if(!ready)status('No indexed faces yet. Add source images, then click Index.',true)}catch(e){status(e.message,true)}finally{if(ticket===epoch){busy=false;controls()}}}
async function refresh(preferredName){busy=true;controls();try{const previousId=items[current]?.id;const data=await api('/api/queries');items=data.queries;ready=data.index_ready&&data.indexed_faces>0;$('indexBadge').textContent=`${data.indexed_faces} indexed faces`;$('querySelect').replaceChildren();items.forEach((item,i)=>{const opt=document.createElement('option');opt.value=i;opt.textContent=item.name;$('querySelect').append(opt)});current=Math.max(0,items.findIndex(x=>preferredName?x.name===preferredName:x.id===previousId));await loadQuery()}catch(e){status(e.message,true)}finally{busy=false;controls()}}
let previewTimer=null;
function hidePreview(){clearTimeout(previewTimer);previewTimer=null;$('preview').hidden=true}
function schedulePreview(match){
 if(!$('preview').hidden)return;
 clearTimeout(previewTimer);
 previewTimer=setTimeout(()=>showPreview(match),400);
}
// Scrolling dismisses both pending and visible previews. A fresh hover or
// pointer movement is required to request another preview afterward.
document.addEventListener('wheel',hidePreview,{passive:true,capture:true});
document.addEventListener('scroll',hidePreview,{passive:true,capture:true});
document.addEventListener('keydown',event=>{if(['Escape','PageDown','PageUp','ArrowDown','ArrowUp','Home','End',' '].includes(event.key))hidePreview()});
function showPreview(match){$('previewImage').src=`/api/index/original/${match.source_id}`;$('previewName').textContent=match.name;$('preview').hidden=false}
$('predict').onclick=async()=>{if(selected===null||busy)return;busy=true;controls();emptyResults('Searching…');status('Comparing the selected face against the index…');try{const matches=await api('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query_id:items[current].id,face_index:selected,limit:Number($('limit').value)})});$('results').replaceChildren();for(const [i,match] of matches.entries()){const card=document.createElement('button');card.className='result';const img=document.createElement('img');img.src=`/api/index/crop/${match.id}`;img.alt=`Matching face ${i+1}`;const rank=document.createElement('span');rank.className='rank';rank.textContent=`#${i+1}`;const name=document.createElement('span');name.className='filename';name.textContent=match.name;const score=document.createElement('span');score.className='score';score.textContent=`Similarity ${match.score.toFixed(3)}`;card.append(img,rank,name,score);card.onmouseenter=card.onmousemove=card.onfocus=()=>schedulePreview(match);card.onmouseleave=card.onblur=hidePreview;$('results').append(card)}if(!matches.length)emptyResults('No indexed faces. Add source images and run index.py.');status(`${matches.length} matches ranked by similarity. Hover a crop to view its original.`)}catch(e){emptyResults('Search could not complete.');status(e.message,true)}finally{busy=false;controls()}};
$('previous').onclick=()=>{if(current>0&&!busy){current--;loadQuery()}};$('next').onclick=()=>{if(current<items.length-1&&!busy){current++;loadQuery()}};$('querySelect').onchange=e=>{current=Number(e.target.value);loadQuery()};$('refresh').onclick=()=>refresh();$('upload').onclick=()=>$('files').click();
$('files').onchange=async()=>{if(!$('files').files.length)return;busy=true;controls();status('Adding query images…');const form=new FormData();for(const file of $('files').files)form.append('files',file);try{const result=await api('/api/upload',{method:'POST',body:form});await refresh(result.added[0]);if(result.errors.length)status(result.errors.join(' · '),true)}catch(e){status(e.message,true)}finally{$('files').value='';busy=false;controls()}};
function indexMessage(state){
 $('indexStatus').hidden=state.status==='idle';
 $('indexStatus').classList.toggle('error',state.status==='error');
 $('indexStatus').textContent=state.status==='running'
   ? `Indexing ${state.current} / ${state.total} images · ${state.faces} faces · ${state.message}`
   : state.message;
}
async function monitorIndex(state){
 indexing=true;controls();emptyResults('Rebuilding the source image index…');
 try{
   while(state.status==='running'){
     indexMessage(state);
     await new Promise(resolve=>setTimeout(resolve,500));
     state=await api('/api/index');
   }
   indexMessage(state);
   await refresh();
 }catch(e){
   indexMessage({status:'error',message:`Could not check indexing progress: ${e.message}. Refresh the page to reconnect.`});
 }finally{indexing=false;controls()}
}
$('index').onclick=async()=>{
 if(busy||indexing)return;
 indexing=true;controls();hidePreview();
 try{await monitorIndex(await api('/api/index',{method:'POST'}))}
 catch(e){indexMessage({status:'error',message:e.message});indexing=false;controls()}
};
async function start(){
 try{
   const state=await api('/api/index');
   if(state.status==='running')await monitorIndex(state);
   else{indexMessage(state);await refresh()}
 }catch(e){status(e.message,true)}
}
start();
</script></body></html>'''


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML


if __name__ == "__main__":
    configure_device(__doc__)
    print("Open http://127.0.0.1:8000 in your browser.")
    uvicorn.run(app, host="127.0.0.1", port=8000)
