import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";
import Tesseract from "https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.esm.min.js";

const BUILD = "0005";
const VERSION = "1.0.4";
const MODEL_ID = "onnx-community/mobilenet_v2_0.35_96";
const $ = id => document.getElementById(id);
let files = [];
let classifierPromise = null;
let busy = false;

$("buildTag").textContent = `BUILD ${BUILD} · 2026-11-30 15:00 KST`;
$("versionText").textContent = `v${VERSION}`;
function addSelectedPhotos(e) {
  const selected = Array.from(e.target.files || []).filter(f => f.type.startsWith("image/"));
  files = [...files, ...selected].slice(0,12);
  renderPreviews();
  e.target.value = "";
}
$("cameraInput").addEventListener("change", addSelectedPhotos);
$("galleryInput").addEventListener("change", addSelectedPhotos);
$("clearBtn").onclick = () => { files=[]; renderPreviews(); $("results").innerHTML=""; $("emptyResult").hidden=false; };
function renderPreviews(){
  $("previewList").innerHTML="";
  files.forEach(f=>{const url=URL.createObjectURL(f);const d=document.createElement("div");d.className="preview";d.innerHTML=`<img alt=""><span></span>`;d.querySelector("img").src=url;d.querySelector("span").textContent=f.name;$("previewList").append(d);});
  $("analyzeBtn").disabled = !files.length || busy;
}
function setStatus(msg,pct){$("progress").hidden=false;$("statusText").textContent=msg;$("progressBar").style.width=`${pct}%`;}
async function getClassifier(){
  if(!classifierPromise){
    env.allowLocalModels = false;
    env.allowRemoteModels = true;
    classifierPromise = pipeline("image-classification", MODEL_ID, { progress_callback: p => {
      if(p.status==="progress" && Number.isFinite(p.progress)) setStatus(`AI 모델 다운로드 중… ${Math.round(p.progress)}%`, Math.round(p.progress)*.25);
      else if(p.status==="initiate") setStatus("AI 모델 파일 준비 중…",8);
    }});
  }
  try{return await classifierPromise;}catch(err){classifierPromise=null;throw err;}
}
async function runOCR(file){
  const worker = await Tesseract.createWorker("kor+eng", 1, { logger:m=>{ if(m.status==="recognizing text") setStatus("명판 문자 인식 중…",65+Math.round((m.progress||0)*25)); }});
  try{const r=await worker.recognize(file);return (r.data.text||"").trim();}finally{await worker.terminate();}
}
function equipmentHints(labels, text){
  const s=(labels.map(x=>x.label).join(" ")+" "+text).toLowerCase();
  const groups=[
    ["펌프 / 모터","pump|motor|impeller|compressor|fan|blower","회전력을 이용해 유체 또는 공기를 이송하는 장치일 수 있습니다.","회전 방향, 진동, 베어링 소음, 윤활 상태와 누유를 확인하세요."],
    ["밸브 / 배관 부품","valve|pipe|fitting|tap|manifold|gauge","유체의 흐름을 차단·조절하거나 배관을 연결하는 부품일 수 있습니다.","명판 압력 등급, 재질, 연결 규격, 누설 및 부식 여부를 확인하세요."],
    ["전기 / 제어 장치","switch|relay|circuit|electrical|sensor|meter|monitor","전기 신호를 감지하거나 설비 동작을 제어하는 장치일 수 있습니다.","정격 전압·전류, 단자 체결, 배선 손상, 표시 상태를 확인하세요."],
    ["기계 / 구동 부품","gear|bearing|shaft|wheel|belt|chain|pulley","동력 전달 또는 회전·직선 운동을 담당하는 기계 부품일 수 있습니다.","마모, 정렬, 장력, 체결 상태 및 보호커버를 확인하세요."]
  ];
  const hit=groups.find(g=>new RegExp(g[1]).test(s));
  return hit ? {name:hit[0],desc:hit[2],maint:hit[3]} : {name:"설비 종류 추가 확인 필요",desc:"일반 이미지 분류 결과만으로 설비 종류를 확정하기 어렵습니다. 전체 설비 사진과 명판 근접 사진을 함께 확인하세요.",maint:"제조사·모델·정격 사양을 확인한 뒤 해당 매뉴얼의 점검 주기를 따르세요."};
}
async function analyzeOne(file, index, total, classifier){
  setStatus(`${index+1}/${total} 사진 분류 중…`,30+Math.round(index/total*30));
  const url=URL.createObjectURL(file);
  let labels=[], modelError="";
  try{labels=await classifier(url);}catch(e){modelError=e.message||String(e);}
  const text=await runOCR(file);
  const hints=equipmentHints(labels,text);
  const top=labels.slice(0,5);
  const div=document.createElement("article");div.className="resultCard";
  const img=document.createElement("img");img.src=url;img.alt="분석 사진";
  const title=document.createElement("div");title.innerHTML=`<h3>${escapeHtml(hints.name)}</h3><div class="muted">${escapeHtml(file.name)}</div>${top.map(x=>`<span class="tag">${escapeHtml(x.label)} ${Math.round(x.score*100)}%</span>`).join("")}`;
  const head=document.createElement("div");head.className="resultTitle";head.append(img,title);div.append(head);
  div.insertAdjacentHTML("beforeend",`<h4>설비 정보 참고</h4><p>${escapeHtml(hints.desc)}</p><p><b>점검 참고:</b> ${escapeHtml(hints.maint)}</p><h4>명판 OCR 결과</h4><div class="ocr">${escapeHtml(text||"인식된 문자가 없습니다. 명판을 가까이에서 선명하게 촬영해 주세요.")}</div>${modelError?`<p class="muted">AI 분류 모델 오류: ${escapeHtml(modelError)} · OCR 결과는 별도로 표시했습니다.</p>`:""}<p class="muted">※ AI 분류는 참고 후보이며, 실제 설비명·사양을 확정하지 않습니다.</p>`);
  $("results").append(div);
  saveHistory({date:new Date().toLocaleString("ko-KR"),file:file.name,name:hints.name,ocr:text,labels:top.map(x=>x.label).join("; ")});
}
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
$("analyzeBtn").onclick=async()=>{
  if(busy||!files.length)return;busy=true;$("analyzeBtn").disabled=true;$("results").innerHTML="";$("emptyResult").hidden=true;
  try{
    setStatus("AI 분석 엔진 연결 중…",3);
    let classifier;
    try{classifier=await getClassifier();}catch(e){classifier=null;setStatus("AI 모델 연결 실패. OCR 분석은 계속 진행합니다.",30);}
    for(let i=0;i<files.length;i++){
      if(classifier) await analyzeOne(files[i],i,files.length,classifier);
      else {
        const text=await runOCR(files[i]);const hint=equipmentHints([],text);
        const d=document.createElement("article");d.className="resultCard";d.innerHTML=`<h3>${escapeHtml(hint.name)}</h3><h4>명판 OCR 결과</h4><div class="ocr">${escapeHtml(text||"인식된 문자가 없습니다.")}</div><p>${escapeHtml(hint.desc)}</p><p class="muted">AI 모델 연결 실패로 OCR만 수행했습니다.</p>`;$("results").append(d);
        saveHistory({date:new Date().toLocaleString("ko-KR"),file:files[i].name,name:hint.name,ocr:text,labels:""});
      }
    }
    setStatus("분석이 완료되었습니다.",100);
  }catch(e){setStatus(`분석 중 오류: ${e.message||e}`,100);}
  finally{busy=false;$("analyzeBtn").disabled=!files.length;}
};
function getHistory(){try{return JSON.parse(localStorage.getItem("sfea_history")||"[]");}catch{return[];}}
function saveHistory(item){const h=getHistory();h.unshift(item);localStorage.setItem("sfea_history",JSON.stringify(h.slice(0,200)));renderHistory();}
function renderHistory(){const h=getHistory();$("history").innerHTML=h.length?h.slice(0,20).map(x=>`<div class="historyItem"><b>${escapeHtml(x.name)}</b><span class="muted">${escapeHtml(x.date)} · ${escapeHtml(x.file)}</span></div>`).join(""):"저장된 기록이 없습니다.";}
$("exportBtn").onclick=()=>{const h=getHistory();if(!h.length)return alert("내보낼 기록이 없습니다.");const rows=[["날짜","파일명","분석 후보","AI 분류","OCR"],...h.map(x=>[x.date,x.file,x.name,x.labels,x.ocr])];const csv="\uFEFF"+rows.map(r=>r.map(v=>`"${String(v??"").replace(/"/g,'""')}"`).join(",")).join("\r\n");const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));a.download="설비분석기록.csv";a.click();URL.revokeObjectURL(a.href);};
$("clearHistoryBtn").onclick=()=>{if(confirm("저장된 분석 기록을 모두 삭제할까요?")){localStorage.removeItem("sfea_history");renderHistory();}};
renderHistory();
if("serviceWorker" in navigator && location.protocol.startsWith("http")) window.addEventListener("load",()=>navigator.serviceWorker.register("./sw.js").catch(console.warn));
