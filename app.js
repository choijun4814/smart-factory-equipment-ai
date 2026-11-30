import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";

const $ = id => document.getElementById(id);
let selectedFile = null, selectedUrl = null, latest = null, classifier = null;
const HISTORY_KEY = "sfeai-history-v1";
const equipmentHints = [
  ["motor", "전동기(모터)"], ["pump", "펌프"], ["valve", "밸브"], ["switch", "스위치"],
  ["gauge", "계기·압력계 후보"], ["meter", "계측기 후보"], ["pipe", "배관 후보"],
  ["conveyor", "컨베이어 후보"], ["crane", "크레인 후보"], ["compressor", "압축기 후보"],
  ["fan", "팬·송풍기 후보"], ["tank", "탱크 후보"], ["generator", "발전기 후보"],
  ["machine", "산업 기계 후보"], ["power", "전원·전기 장치 후보"]
];

function setProgress(pct, label, detail="") {
  $("progressBar").style.width = `${pct}%`;
  $("progressText").textContent = label;
  $("progressDetail").textContent = detail;
}
function showPhoto(file) {
  if (selectedUrl) URL.revokeObjectURL(selectedUrl);
  selectedFile = file; selectedUrl = URL.createObjectURL(file);
  $("preview").src = selectedUrl; $("previewWrap").classList.remove("hidden");
  $("analyzeBtn").disabled = false; $("resultPanel").classList.add("hidden");
}
$("cameraInput").addEventListener("change", e => e.target.files[0] && showPhoto(e.target.files[0]));
$("fileInput").addEventListener("change", e => e.target.files[0] && showPhoto(e.target.files[0]));
$("clearPhoto").addEventListener("click", () => {
  selectedFile=null; if(selectedUrl) URL.revokeObjectURL(selectedUrl); selectedUrl=null;
  $("previewWrap").classList.add("hidden"); $("analyzeBtn").disabled=true;
  $("cameraInput").value=""; $("fileInput").value="";
});

async function getClassifier() {
  if (classifier) return classifier;
  env.allowLocalModels = false;
  classifier = await pipeline("image-classification", "Xenova/mobilenet_v2", {
    progress_callback: p => {
      if (p.status === "progress") setProgress(15, "AI 모델 다운로드", `${p.file || "모델"} ${Math.round(p.progress || 0)}%`);
      else if (p.status) setProgress(15, "AI 모델 준비", p.status);
    }
  });
  return classifier;
}
function mapEquipment(label) {
  const lower = label.toLowerCase();
  for (const [key, ko] of equipmentHints) if (lower.includes(key)) return ko;
  return null;
}
async function runOCR(file) {
  if (!window.Tesseract) throw new Error("OCR 라이브러리를 불러오지 못했습니다. 인터넷 연결을 확인하세요.");
  const worker = await Tesseract.createWorker("eng+kor", 1, {
    logger: m => {
      if (m.status === "recognizing text") setProgress(78, "명판 글자 판독", `OCR ${Math.round(m.progress*100)}%`);
    }
  });
  try {
    const result = await worker.recognize(file);
    return (result.data.text || "").trim();
  } finally { await worker.terminate(); }
}
function fmtBytes(n){if(!n)return "확인 불가";const u=["B","KB","MB","GB"];let i=0;while(n>=1024&&i<u.length-1){n/=1024;i++;}return `${n.toFixed(i?1:0)} ${u[i]}`;}
async function readMeta(file) {
  const rows = [
    ["파일명", file.name], ["파일 크기", fmtBytes(file.size)],
    ["파일 형식", file.type || "확인 불가"], ["마지막 수정", new Date(file.lastModified).toLocaleString("ko-KR")]
  ];
  try {
    const img = new Image(); const url=URL.createObjectURL(file);
    await new Promise((res,rej)=>{img.onload=res;img.onerror=rej;img.src=url;});
    rows.push(["해상도", `${img.naturalWidth} × ${img.naturalHeight}px`]); URL.revokeObjectURL(url);
  } catch {}
  try {
    if(window.exifr){const ex=await exifr.parse(file); if(ex){
      if(ex.Make) rows.push(["카메라 제조사",ex.Make]);
      if(ex.Model) rows.push(["카메라 기종",ex.Model]);
      if(ex.DateTimeOriginal) rows.push(["촬영 날짜",new Date(ex.DateTimeOriginal).toLocaleString("ko-KR")]);
      if(ex.GPSLatitude && ex.GPSLongitude) rows.push(["GPS",`${ex.GPSLatitude}, ${ex.GPSLongitude}`]);
    }}
  } catch {}
  return rows;
}
function renderMeta(rows){$("metaList").innerHTML="";for(const [k,v] of rows){const dt=document.createElement("dt"),dd=document.createElement("dd");dt.textContent=k;dd.textContent=v;$("metaList").append(dt,dd);}}
function renderClasses(results) {
  const ul=$("classList");ul.innerHTML="";
  results.slice(0,5).forEach(r=>{const li=document.createElement("li");li.textContent=`${r.label} · 신뢰도 ${(r.score*100).toFixed(1)}%`;ul.append(li);});
  const top=results[0]; const mapped=top?mapEquipment(top.label):null;
  $("equipmentResult").textContent = mapped ? `${mapped} (AI 후보)` : top ? `${top.label} (AI 분류 후보)` : "뚜렷한 분류 결과가 없습니다.";
  $("equipmentCaution").textContent = "범용 이미지 분류 결과입니다. 산업 설비 전용 식별 결과가 아니므로 사진의 형태·명판·태그와 대조하세요.";
}
$("analyzeBtn").addEventListener("click", async()=>{
  if(!selectedFile)return;
  $("progressPanel").classList.remove("hidden");$("resultPanel").classList.add("hidden");
  $("analyzeBtn").disabled=true;
  try{
    setProgress(5,"사진 준비","사진 크기와 파일 정보를 확인합니다.");
    const meta=await readMeta(selectedFile);
    setProgress(15,"AI 모델 준비","최초 실행 시 모델 다운로드가 필요합니다.");
    const model=await getClassifier();
    setProgress(55,"설비 이미지 분류","사진에서 보이는 사물의 후보를 분석합니다.");
    const predictions=await model(selectedUrl,{top_k:5});
    renderClasses(predictions);
    setProgress(72,"명판 글자 판독","한글·영문 OCR을 실행합니다.");
    let ocr="";
    try{ocr=await runOCR(selectedFile);}catch(e){ocr=`OCR 오류: ${e.message}`;}
    $("ocrResult").textContent=ocr || "읽을 수 있는 글자를 찾지 못했습니다. 명판을 가까이서 정면으로 촬영해 보세요.";
    renderMeta(meta);
    $("resultNote").value=$("noteInput").value;
    latest={id:Date.now(),date:new Date().toISOString(),name:selectedFile.name,note:$("noteInput").value,classes:predictions,ocr,meta,photo:selectedUrl};
    $("resultPanel").classList.remove("hidden");
    setProgress(100,"분석 완료","결과를 확인하고 필요한 내용을 직접 수정·기록하세요.");
  }catch(e){
    setProgress(0,"분석 실패",e.message || "오류가 발생했습니다.");
    alert("분석 중 문제가 발생했습니다.\n"+(e.message||e));
  }finally{$("analyzeBtn").disabled=false;}
});
$("copyOcrBtn").addEventListener("click",async()=>{try{await navigator.clipboard.writeText($("ocrResult").textContent);$("copyOcrBtn").textContent="복사 완료";setTimeout(()=>$("copyOcrBtn").textContent="판독 글자 복사",1500);}catch{alert("복사할 수 없습니다.");}});
function getHistory(){try{return JSON.parse(localStorage.getItem(HISTORY_KEY)||"[]");}catch{return [];}}
function saveHistory(){
  if(!latest)return;
  const note=$("resultNote").value;
  const item={...latest,note,photoData:null};
  const canvas=document.createElement("canvas"),img=new Image();img.src=latest.photo;
  img.onload=()=>{const max=640,scale=Math.min(1,max/Math.max(img.width,img.height));canvas.width=img.width*scale;canvas.height=img.height*scale;canvas.getContext("2d").drawImage(img,0,0,canvas.width,canvas.height);item.photoData=canvas.toDataURL("image/jpeg",.65);persist(item);};
  img.onerror=()=>persist(item);
}
function persist(item){
  const hist=getHistory();hist.unshift(item);
  try{localStorage.setItem(HISTORY_KEY,JSON.stringify(hist.slice(0,80)));renderHistory();$("saveBtn").textContent="저장 완료";setTimeout(()=>$("saveBtn").textContent="기록 저장",1500);}
  catch{alert("저장 공간이 부족합니다. 오래된 기록을 CSV로 내보내거나 삭제해 주세요.");}
}
$("saveBtn").addEventListener("click",saveHistory);
function renderHistory(){
  const hist=getHistory(),box=$("historyList");box.innerHTML="";
  if(!hist.length){box.innerHTML='<p class="hint">저장된 기록이 없습니다.</p>';return;}
  hist.forEach(item=>{
    const row=document.createElement("div");row.className="history-item";
    const im=document.createElement("img");im.src=item.photoData||"";im.alt="";
    const info=document.createElement("div"),strong=document.createElement("strong"),small=document.createElement("small");
    strong.textContent=item.classes?.[0]?.label||"분석 기록";small.textContent=new Date(item.date).toLocaleString("ko-KR")+" · "+(item.name||"사진");
    info.append(strong,small);
    const del=document.createElement("button");del.textContent="삭제";del.addEventListener("click",()=>{localStorage.setItem(HISTORY_KEY,JSON.stringify(getHistory().filter(x=>x.id!==item.id)));renderHistory();});
    row.append(im,info,del);box.append(row);
  });
}
$("clearHistoryBtn").addEventListener("click",()=>{if(confirm("저장된 분석 기록을 모두 삭제할까요?")){localStorage.removeItem(HISTORY_KEY);renderHistory();}});
$("exportBtn").addEventListener("click",()=>{
  const hist=getHistory();if(!hist.length){alert("내보낼 기록이 없습니다.");return;}
  const esc=v=>'"'+String(v??"").replaceAll('"','""')+'"';
  const rows=[["날짜","파일명","AI 분류 후보","신뢰도","OCR","메모"],...hist.map(x=>[new Date(x.date).toLocaleString("ko-KR"),x.name,x.classes?.[0]?.label,(x.classes?.[0]?.score*100||0).toFixed(1)+"%",x.ocr,x.note])];
  const csv="\uFEFF"+rows.map(r=>r.map(esc).join(",")).join("\r\n");
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));a.download="설비분석기록.csv";a.click();URL.revokeObjectURL(a.href);
});
renderHistory();
if("serviceWorker" in navigator) window.addEventListener("load",()=>navigator.serviceWorker.register("./sw.js").catch(console.warn));


// Build/version display and PWA update handling
async function loadBuildInfo() {
  try {
    const res = await fetch("./version.json", { cache: "no-store" });
    if (!res.ok) return;
    const v = await res.json();
    const label = `BUILD ${v.build} · ${v.date} ${v.time || ""} KST`;
    const header = document.getElementById("buildTag");
    const footer = document.getElementById("footerBuild");
    if (header) header.textContent = label;
    if (footer) footer.textContent = label;
    document.title = `설비 사진 분석기 · ${v.build}`;
  } catch (e) { console.warn("버전 정보를 읽지 못했습니다.", e); }
}
loadBuildInfo();

function showUpdateNotice() {
  if (document.getElementById("updateNotice")) return;
  const notice = document.createElement("div");
  notice.id = "updateNotice";
  notice.className = "update-notice";
  notice.innerHTML = '<span>새 업데이트가 준비되었습니다.</span><button type="button" id="applyUpdateBtn">업데이트 적용</button>';
  document.body.prepend(notice);
  document.getElementById("applyUpdateBtn").addEventListener("click", async () => {
    const reg = await navigator.serviceWorker.getRegistration();
    if (reg && reg.waiting) {
      reg.waiting.postMessage({ type: "SKIP_WAITING" });
    } else {
      location.reload();
    }
  });
}
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (!window.__sfeaiReloaded) {
      window.__sfeaiReloaded = true;
      location.reload();
    }
  });
  navigator.serviceWorker.getRegistration().then(reg => {
    if (!reg) return;
    if (reg.waiting) showUpdateNotice();
    reg.addEventListener("updatefound", () => {
      const worker = reg.installing;
      if (!worker) return;
      worker.addEventListener("statechange", () => {
        if (worker.state === "installed" && navigator.serviceWorker.controller) showUpdateNotice();
      });
    });
    reg.update().catch(()=>{});
  }).catch(()=>{});
}
