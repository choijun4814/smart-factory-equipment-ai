import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";
import Tesseract from "https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.esm.min.js";

const BUILD = "0010";
const VERSION = "1.4.1";
const BUILD_STAMP = "2026-11-30 KST";
const MODEL_ID = "onnx-community/mobilenet_v2_0.35_96";
const CLIP_MODEL_ID = "Xenova/clip-vit-base-patch32";
const SETTINGS_KEY = "sfea_settings";
const MAX_FILES = 12;
const MAX_SIDE = 1600;        // 분석용 최대 변 길이(px) - 폰 사진 속도/메모리 개선
const HISTORY_KEY = "sfea_history";
const HISTORY_MAX = 200;

const $ = id => document.getElementById(id);
let files = [];
let previewUrls = [];
let classifierPromise = null;
let ocrWorkerPromise = null;
let busy = false;
const qualityWarn = new Map();

/* ---------- 설정 ---------- */
const DEFAULTS = {model:"clip",customId:"",skipGuide:false,parts:true};
function loadSettings(){try{return {...DEFAULTS,...JSON.parse(localStorage.getItem(SETTINGS_KEY)||"{}")};}catch{return {...DEFAULTS};}}
let settings = loadSettings();
function setSetting(k,v){settings[k]=v;try{localStorage.setItem(SETTINGS_KEY,JSON.stringify(settings));}catch{}}

$("buildTag").textContent = `BUILD ${BUILD} · ${BUILD_STAMP}`;
$("versionText").textContent = `v${VERSION}`;

/* ---------- 유틸 ---------- */
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function fileKey(f){return `${f.name}|${f.size}|${f.lastModified}`;}
function notice(msg){const el=$("notice");el.textContent=msg;el.hidden=!msg;}
function setStatus(msg,pct){
  $("progress").hidden=false;
  $("statusText").textContent=msg;
  if(Number.isFinite(pct)) $("progressBar").style.width=`${Math.max(0,Math.min(100,pct))}%`;
}

/* ---------- 사진 선택 / 미리보기 ---------- */
function addSelectedPhotos(e){
  if(busy){e.target.value="";return;}
  const selected=Array.from(e.target.files||[]).filter(f=>f.type.startsWith("image/"));
  e.target.value="";
  const known=new Set(files.map(fileKey));
  const fresh=selected.filter(f=>!known.has(fileKey(f)));
  const dup=selected.length-fresh.length;
  const room=MAX_FILES-files.length;
  files=[...files,...fresh.slice(0,Math.max(0,room))];
  const msgs=[];
  if(dup) msgs.push(`중복 사진 ${dup}장은 제외했습니다.`);
  if(fresh.length>room) msgs.push(`최대 ${MAX_FILES}장까지만 선택할 수 있어 ${fresh.length-Math.max(0,room)}장을 제외했습니다.`);
  notice(msgs.join(" "));
  renderPreviews();
  fresh.forEach(async f=>{qualityWarn.set(fileKey(f),await checkQuality(f));if(!busy)renderPreviews();});
}
$("cameraInput").addEventListener("change",addSelectedPhotos);
$("galleryInput").addEventListener("change",addSelectedPhotos);

function revokePreviews(){previewUrls.forEach(u=>URL.revokeObjectURL(u));previewUrls=[];}
function renderPreviews(){
  revokePreviews();
  const list=$("previewList");
  list.innerHTML="";
  files.forEach((f,i)=>{
    const url=URL.createObjectURL(f);previewUrls.push(url);
    const d=document.createElement("div");d.className="preview";
    const img=document.createElement("img");img.alt="";img.src=url;
    const name=document.createElement("span");name.textContent=f.name;
    const rm=document.createElement("button");rm.type="button";rm.className="removeBtn";rm.textContent="✕";rm.setAttribute("aria-label",`${f.name} 제거`);
    rm.onclick=()=>{if(busy)return;files.splice(i,1);notice("");renderPreviews();};
    d.append(img,name,rm);
    const w=qualityWarn.get(fileKey(f));
    if(w&&w.length){const b=document.createElement("em");b.className="warnBadge";b.textContent=`⚠ ${w.join("·")}`;d.append(b);}
    list.append(d);
  });
  $("analyzeBtn").disabled=!files.length||busy;
  $("fileCount").textContent=files.length?`${files.length}/${MAX_FILES}장 선택됨`:"";
}
$("clearBtn").onclick=()=>{
  if(busy)return;
  files=[];notice("");renderPreviews();
  $("results").innerHTML="";$("emptyResult").hidden=false;$("progress").hidden=true;
};

/* ---------- 이미지 전처리 ---------- */
async function prepareImage(file){
  try{
    const bmp=await createImageBitmap(file); // EXIF 회전 자동 반영
    const scale=Math.min(1,MAX_SIDE/Math.max(bmp.width,bmp.height));
    const w=Math.max(1,Math.round(bmp.width*scale)),h=Math.max(1,Math.round(bmp.height*scale));
    const canvas=document.createElement("canvas");canvas.width=w;canvas.height=h;
    canvas.getContext("2d").drawImage(bmp,0,0,w,h);
    bmp.close?.();
    const blob=await new Promise(res=>canvas.toBlob(res,"image/jpeg",0.92));
    if(!blob) throw new Error("이미지 변환 실패");
    return blob;
  }catch{return file;} // 변환 실패 시 원본 사용
}

/* ---------- 촬영 품질 점검 (간이 휴리스틱) ---------- */
async function checkQuality(file){
  try{
    const bmp=await createImageBitmap(file);
    const sc=Math.min(1,320/Math.max(bmp.width,bmp.height));
    const w=Math.max(8,Math.round(bmp.width*sc)),h=Math.max(8,Math.round(bmp.height*sc));
    const c=document.createElement("canvas");c.width=w;c.height=h;
    const x=c.getContext("2d",{willReadFrequently:true});x.drawImage(bmp,0,0,w,h);bmp.close?.();
    const d=x.getImageData(0,0,w,h).data,g=new Float32Array(w*h);
    let sum=0,over=0;
    for(let i=0;i<w*h;i++){const v=.299*d[i*4]+.587*d[i*4+1]+.114*d[i*4+2];g[i]=v;sum+=v;if(v>245)over++;}
    let l1=0,l2=0,n=0;
    for(let y=1;y<h-1;y++)for(let xx=1;xx<w-1;xx++){const i=y*w+xx,l=4*g[i]-g[i-1]-g[i+1]-g[i-w]-g[i+w];l1+=l;l2+=l*l;n++;}
    const warns=[];
    if(sum/(w*h)<60)warns.push("어두움");
    if(over/(w*h)>0.08)warns.push("빛 반사");
    if(l2/n-(l1/n)**2<40)warns.push("흐림");
    return warns;
  }catch{return[];}
}

/* ---------- AI 분류 (모델 선택형) ---------- */
// CLIP 제로샷 후보: ko=표시명, en=프롬프트, g=GROUPS 인덱스(null=설비 아님)
const EQUIP=[
  {ko:"펌프",en:"an industrial centrifugal pump",g:0},{ko:"전동기(모터)",en:"an industrial electric motor",g:0},
  {ko:"공기압축기",en:"an air compressor",g:0},{ko:"송풍기·팬",en:"an industrial fan or blower",g:0},
  {ko:"밸브",en:"an industrial valve",g:1},{ko:"배관·피팅",en:"industrial pipes and fittings",g:1},{ko:"압력계",en:"a pressure gauge",g:1},
  {ko:"제어반·분전반",en:"an electrical control panel",g:2},{ko:"인버터·PLC",en:"an inverter or PLC controller",g:2},{ko:"산업용 센서",en:"an industrial sensor",g:2},
  {ko:"감속기·기어박스",en:"an industrial gearbox",g:3},{ko:"베어링",en:"a bearing",g:3},{ko:"벨트·체인 구동부",en:"a belt or chain drive",g:3},
  {ko:"컨베이어",en:"a factory conveyor",g:4},{ko:"산업용 로봇",en:"an industrial robot arm",g:5},{ko:"공작기계(CNC)",en:"a CNC machine tool",g:6},
  {ko:"탱크·열교환기",en:"a storage tank or heat exchanger",g:7},{ko:"공압·유압 실린더",en:"a pneumatic or hydraulic cylinder",g:8},
  {ko:"명판·라벨",en:"an equipment nameplate label",g:null},
  {ko:"사람",en:"a person",g:null},{ko:"풍경",en:"outdoor scenery",g:null},{ko:"서류",en:"a paper document",g:null}
];
const classifiers={};
function progressCb(p){
  if(p.status==="progress"&&Number.isFinite(p.progress)) setStatus(`AI 모델 다운로드 중… ${Math.round(p.progress)}%`,Math.round(p.progress)*.25);
  else if(p.status==="initiate") setStatus("AI 모델 파일 준비 중…",8);
}
async function loadClassifier(){
  env.allowLocalModels=false;env.allowRemoteModels=true;
  if(settings.model==="clip"){
    const p=await pipeline("zero-shot-image-classification",CLIP_MODEL_ID,{progress_callback:progressCb});
    const en=EQUIP.map(e=>e.en);
    return async url=>(await p(url,en,{hypothesis_template:"a photo of {}."})).slice(0,5).map(x=>{
      const e=EQUIP.find(q=>q.en===x.label);return {label:e?e.ko:x.label,score:x.score,g:e?e.g:null};
    });
  }
  if(settings.model==="custom"){
    if(!/^[\w.-]+\/[\w.-]+$/.test(settings.customId)) throw new Error("모델 ID 형식 오류 (예: 계정명/모델명)");
    const p=await pipeline("image-classification",settings.customId,{progress_callback:progressCb});
    return async url=>await p(url,{top_k:5});
  }
  const p=await pipeline("image-classification",MODEL_ID,{progress_callback:progressCb});
  return async url=>await p(url);
}
function getClassifier(){
  const key=settings.model==="custom"?`custom:${settings.customId}`:settings.model;
  if(!classifiers[key]) classifiers[key]=loadClassifier().catch(e=>{delete classifiers[key];throw e;});
  return classifiers[key];
}

/* ---------- OCR (워커 1개 재사용) ---------- */
let ocrBase=65,ocrSpan=25;
async function getOcrWorker(){
  if(!ocrWorkerPromise){
    ocrWorkerPromise=Tesseract.createWorker("kor+eng",1,{logger:m=>{
      if(m.status==="recognizing text") setStatus("명판 문자 인식 중…",ocrBase+Math.round((m.progress||0)*ocrSpan));
      else if(String(m.status).includes("loading")) setStatus("문자 인식 엔진 준비 중…",ocrBase);
    }});
  }
  try{return await ocrWorkerPromise;}catch(err){ocrWorkerPromise=null;throw err;}
}
async function terminateOcr(){
  if(!ocrWorkerPromise)return;
  const p=ocrWorkerPromise;ocrWorkerPromise=null;
  try{const w=await p;await w.terminate();}catch{}
}
async function runOCR(blob){
  const worker=await getOcrWorker();
  const r=await worker.recognize(blob);
  return (r.data.text||"").replace(/[ \t]+\n/g,"\n").replace(/\n{3,}/g,"\n\n").trim();
}

/* ---------- 명판 정보 추출 ---------- */
function parseNameplate(text){
  const t=text.replace(/[Oo](?=\d)/g,"0");
  const pick=(re,fmt)=>{const m=t.match(re);return m?fmt(m):null;};
  const rows=[
    ["모델",pick(/(?:MODEL|MOD\.?|TYPE|형식|모델명?)\s*[:：.]?\s*([A-Za-z0-9][A-Za-z0-9\-_/.]{2,})/i,m=>m[1])],
    ["제조번호",pick(/(?:S\/?N|SERIAL(?:\s*NO\.?)?|제조\s*번호|Ser\.?\s*No\.?)\s*[:：.]?\s*([A-Za-z0-9\-_/]{3,})/i,m=>m[1])],
    ["전압",pick(/(\d{2,4}(?:\s*[/~\-]\s*\d{2,4})?)\s*V\b/,m=>`${m[1].replace(/\s+/g,"")} V`)],
    ["전류",pick(/(\d+(?:\.\d+)?)\s*A\b/,m=>`${m[1]} A`)],
    ["출력",pick(/(\d+(?:\.\d+)?)\s*(kW|HP|W)\b/i,m=>`${m[1]} ${m[2].toUpperCase().replace("KW","kW")}`)],
    ["주파수",pick(/(\d{2}(?:\s*[/~]\s*\d{2})?)\s*Hz\b/i,m=>`${m[1].replace(/\s+/g,"")} Hz`)],
    ["회전수",pick(/(\d{3,5})\s*(?:r\/?min|rpm|min-1)\b/i,m=>`${m[1]} rpm`)],
    ["보호등급",pick(/\bIP\s?(\d{2})\b/i,m=>`IP${m[1]}`)],
    ["압력",pick(/(\d+(?:\.\d+)?)\s*(MPa|kPa|bar|kgf\/cm2|psi)\b/i,m=>`${m[1]} ${m[2]}`)],
    ["제조년",pick(/(?:DATE|MFG|제조\s*년\s*월?|제조일)\s*[:：.]?\s*((?:19|20)\d{2}[./\-]?\d{0,2})/i,m=>m[1])]
  ];
  return rows.filter(r=>r[1]);
}

/* ---------- 설비 후보 추정 ---------- */
const GROUPS=[
  {name:"펌프 / 모터",en:/\b(pump|motor|impeller|compressor|fan|blower|turbine)\b/,ko:/펌프|모터|전동기|압축기|송풍기|팬|블로어/,desc:"회전력을 이용해 유체 또는 공기를 이송하는 장치일 수 있습니다.",maint:"회전 방향, 진동, 베어링 소음, 윤활 상태와 누유를 확인하세요."},
  {name:"밸브 / 배관 부품",en:/\b(valve|pipe|fitting|tap|manifold|gauge|hose|flange)\b/,ko:/밸브|배관|파이프|플랜지|게이지|호스/,desc:"유체의 흐름을 차단·조절하거나 배관을 연결하는 부품일 수 있습니다.",maint:"명판 압력 등급, 재질, 연결 규격, 누설 및 부식 여부를 확인하세요."},
  {name:"전기 / 제어 장치",en:/\b(switch|relay|circuit|electrical|sensor|meter|monitor|breaker|plc|inverter|panel)\b/,ko:/스위치|릴레이|차단기|센서|계측|인버터|제어반|분전반|전원/,desc:"전기 신호를 감지하거나 설비 동작을 제어하는 장치일 수 있습니다.",maint:"정격 전압·전류, 단자 체결, 배선 손상, 표시 상태를 확인하세요."},
  {name:"기계 / 구동 부품",en:/\b(gear|gearbox|bearing|shaft|wheel|belt|chain|pulley|reducer)\b/,ko:/기어|감속기|베어링|축|벨트|체인|풀리/,desc:"동력 전달 또는 회전·직선 운동을 담당하는 기계 부품일 수 있습니다.",maint:"마모, 정렬, 장력, 체결 상태 및 보호커버를 확인하세요."},
  {name:"컨베이어 / 이송 설비",en:/\b(conveyor|roller|hopper|feeder)\b/,ko:/컨베이어|롤러|호퍼|피더/,desc:"자재나 제품을 연속적으로 이송하는 설비일 수 있습니다.",maint:"벨트 장력·사행, 롤러 회전, 구동부 소음, 비상정지 장치를 확인하세요."},
  {name:"산업용 로봇 / 자동화",en:/\b(robot|manipulator|gripper|actuator)\b/,ko:/로봇|그리퍼|매니퓰레이터|액추에이터/,desc:"반복 작업을 자동으로 수행하는 로봇·자동화 설비일 수 있습니다.",maint:"안전 펜스·센서, 감속기 윤활, 케이블 손상, 티칭 포인트를 확인하세요."},
  {name:"공작기계 (CNC 등)",en:/\b(cnc|lathe|milling|machine tool|spindle)\b/,ko:/공작기계|CNC|선반|밀링|스핀들/,desc:"금속·부품을 절삭·가공하는 공작기계일 수 있습니다.",maint:"스핀들 진동, 냉각수·윤활유, 가이드 마모, 도어 인터록을 확인하세요."},
  {name:"탱크 / 열교환기 / 용기",en:/\b(tank|vessel|boiler|heat exchanger|reservoir)\b/,ko:/탱크|열교환기|보일러|용기|저장조/,desc:"유체를 저장하거나 열을 교환하는 용기류일 수 있습니다.",maint:"압력·온도 등급, 안전밸브, 누설·부식, 레벨 표시를 확인하세요."},
  {name:"공압 / 유압 부품",en:/\b(cylinder|hydraulic|pneumatic|solenoid)\b/,ko:/실린더|유압|공압|솔레노이드/,desc:"공기압·유압으로 직선 동력을 만드는 부품일 수 있습니다.",maint:"작동 압력, 누설(씰), 호스 상태, 로드 긁힘을 확인하세요."}
];
function equipmentHints(labels,text){
  const hasG=labels.some(l=>l.g!==undefined); // CLIP 라벨은 점수로만 판정(라벨명 키워드 중복 집계 방지)
  const s=((hasG?"":labels.map(x=>x.label).join(" "))+" "+text).toLowerCase();
  let best=null,bestScore=0;
  GROUPS.forEach((g,gi)=>{
    let hits=(s.match(new RegExp(g.en.source,"g"))||[]).length+(s.match(new RegExp(g.ko.source,"g"))||[]).length;
    labels.forEach(l=>{if(l.g===gi)hits+=l.score*3;});
    if(hits>bestScore&&hits>=0.45){best=g;bestScore=hits;}
  });
  return best?{name:best.name,desc:best.desc,maint:best.maint}:{
    name:"설비 종류 추가 확인 필요",
    desc:"일반 이미지 분류 결과만으로 설비 종류를 확정하기 어렵습니다. 전체 설비 사진과 명판 근접 사진을 함께 확인하세요.",
    maint:"제조사·모델·정격 사양을 확인한 뒤 해당 매뉴얼의 점검 주기를 따르세요."
  };
}

/* ---------- 부위별 화살표 표시 ---------- */
const EQUIP_DESC={
  "펌프":"액체를 흡입해 배관으로 밀어 보내는 이송 장치입니다. 모터와 한 몸으로 설치되는 경우가 많습니다.",
  "전동기(모터)":"전기를 회전력으로 바꿔 펌프·팬·기어박스 등을 구동하는 장치입니다.",
  "공기압축기":"공기를 압축해 공압 설비에 공급하는 장치입니다. 보통 탱크와 함께 설치됩니다.",
  "송풍기·팬":"공기나 가스를 불어 보내거나 환기·냉각하는 장치입니다.",
  "밸브":"배관 속 유체의 흐름을 열고 닫거나 조절하는 부품입니다.",
  "배관·피팅":"유체를 이송하는 관과 연결 부품(엘보, 플랜지 등)입니다.",
  "압력계":"배관·용기 내부의 압력을 표시하는 계기입니다.",
  "제어반·분전반":"전원 분배와 설비 제어 기기가 들어 있는 함입니다.",
  "인버터·PLC":"모터 속도 제어(인버터) 또는 설비 순서 제어(PLC)를 하는 제어 장치입니다.",
  "산업용 센서":"온도·압력·위치 등을 감지해 신호로 보내는 부품입니다.",
  "감속기·기어박스":"모터의 회전 속도를 낮추고 힘(토크)을 키워 전달하는 장치입니다.",
  "베어링":"회전축을 지지하고 마찰을 줄이는 부품입니다.",
  "벨트·체인 구동부":"벨트나 체인으로 동력을 전달하는 구동부입니다.",
  "컨베이어":"제품·자재를 연속으로 이송하는 설비입니다.",
  "산업용 로봇":"반복 작업을 자동으로 수행하는 로봇 팔입니다.",
  "공작기계(CNC)":"금속 등을 절삭·가공하는 수치제어 기계입니다.",
  "탱크·열교환기":"유체를 저장하거나 열을 주고받는 용기·장치입니다.",
  "공압·유압 실린더":"공기압·유압으로 직선 운동을 만드는 구동 부품입니다.",
  "명판·라벨":"제조사·모델·정격 사양이 적힌 판입니다. 가까이 찍으면 OCR로 읽을 수 있습니다."
};
const NON_EQUIP=new Set(["사람","풍경","서류"]);
const posName=(x,y)=>((y<.38?"위쪽":y>.62?"아래쪽":"")+" "+(x<.38?"왼쪽":x>.62?"오른쪽":"")).trim()||"중앙";
async function findParts(blob,classifier,top,index,total){
  const isClip=settings.model==="clip";
  const cands=[];
  const add=(l,x,y)=>{
    if(!l)return;
    if(isClip?(NON_EQUIP.has(l.label)||l.score<0.28):l.score<0.15)return;
    cands.push({label:l.label,score:l.score,x,y,g:l.g});
  };
  if(isClip&&settings.parts){
    const bmp=await createImageBitmap(blob);
    const cs=[.22,.5,.78],regions=[];
    for(const cy of cs)for(const cx of cs)regions.push([cx,cy,.46]); // 3x3 겹치는 영역
    for(let i=0;i<regions.length;i++){
      const [cx,cy,sz]=regions[i];
      setStatus(`${index+1}/${total} 부위 분석 중… (${i+1}/${regions.length})`,ocrBase+ocrSpan);
      try{
        const w=bmp.width*sz,h=bmp.height*sz,k=Math.min(1,320/Math.max(w,h));
        const c=document.createElement("canvas");c.width=Math.max(8,Math.round(w*k));c.height=Math.max(8,Math.round(h*k));
        c.getContext("2d").drawImage(bmp,cx*bmp.width-w/2,cy*bmp.height-h/2,w,h,0,0,c.width,c.height);
        const bl=await new Promise(r=>c.toBlob(r,"image/jpeg",0.9));
        const u=URL.createObjectURL(bl);
        try{const r=await classifier(u);add(r[0],cx,cy);}finally{URL.revokeObjectURL(u);}
      }catch{}
    }
    bmp.close?.();
  }
  if(!cands.length) add(top[0],.5,.5);
  cands.sort((a,b)=>b.score-a.score);
  const picked=[];
  for(const c of cands){
    if(picked.length>=6)break;
    if(picked.filter(p=>p.label===c.label).length>=2)continue;
    if(picked.some(p=>p.label===c.label&&Math.hypot(p.x-c.x,p.y-c.y)<.35))continue;
    picked.push(c);
  }
  return picked.map((p,i)=>({...p,n:i+1}));
}
function drawArrow(x,x1,y1,x2,y2,fs){
  const ang=Math.atan2(y2-y1,x2-x1),hl=fs*.9;
  const ex=x2-Math.cos(ang)*fs*.35,ey=y2-Math.sin(ang)*fs*.35;
  for(const [col,lw] of [["rgba(0,0,0,.75)",fs*.34],["#ffd400",fs*.18]]){
    x.strokeStyle=col;x.fillStyle=col;x.lineWidth=lw;x.lineCap="round";x.lineJoin="round";
    x.beginPath();x.moveTo(x1,y1);x.lineTo(ex,ey);x.stroke();
    x.beginPath();x.moveTo(ex,ey);
    x.lineTo(ex-hl*Math.cos(ang-.45),ey-hl*Math.sin(ang-.45));
    x.lineTo(ex-hl*Math.cos(ang+.45),ey-hl*Math.sin(ang+.45));x.closePath();x.fill();
  }
}
async function drawAnnotated(blob,parts){
  const bmp=await createImageBitmap(blob);
  const W=Math.min(1000,bmp.width),H=Math.round(bmp.height*W/bmp.width);
  const c=document.createElement("canvas");c.width=W;c.height=H;
  const x=c.getContext("2d");x.drawImage(bmp,0,0,W,H);bmp.close?.();
  const fs=Math.max(16,Math.round(W*.042)),pad=Math.round(fs*.45),bh=fs+pad*2;
  x.font=`700 ${fs}px "Noto Sans KR",system-ui,sans-serif`;x.textBaseline="middle";
  const items=parts.map(p=>({...p,tx:p.x*W,ty:p.y*H,text:`${p.n}. ${p.label}`})).sort((a,b)=>a.ty-b.ty);
  const used={L:[],R:[]};
  for(const it of items){
    it.w=x.measureText(it.text).width+pad*2;it.side=it.x<.5?"L":"R";
    let y=Math.min(Math.max(it.ty-bh/2,6),H-bh-6);
    for(const o of used[it.side]) if(y<o+bh+6&&y+bh>o-6) y=o+bh+6;
    it.by=Math.min(y,H-bh-6);it.bx=it.side==="L"?8:W-it.w-8;used[it.side].push(it.by);
  }
  for(const it of items){
    const ax=it.side==="L"?it.bx+it.w:it.bx,ay=it.by+bh/2;
    drawArrow(x,ax,ay,it.tx,it.ty,fs);
    x.fillStyle="#fff";x.strokeStyle="#10243a";x.lineWidth=3;
    x.beginPath();x.arc(it.tx,it.ty,fs*.3,0,7);x.fill();x.stroke();
    x.fillStyle="rgba(16,36,58,.92)";x.strokeStyle="#ffd400";x.lineWidth=2.5;
    x.fillRect(it.bx,it.by,it.w,bh);x.strokeRect(it.bx,it.by,it.w,bh);
    x.fillStyle="#fff";x.fillText(it.text,it.bx+pad,it.by+bh/2+1);
  }
  return c;
}
function openBig(cv){
  cv.toBlob(b=>{
    const u=URL.createObjectURL(b);$("bigImg").src=u;
    const d=$("bigDialog");d.onclose=()=>URL.revokeObjectURL(u);
    if(d.showModal)d.showModal();
  },"image/jpeg",.92);
}
$("bigClose").onclick=()=>$("bigDialog").close();

/* ---------- 사진 1장 분석 ---------- */
async function analyzeOne(file,index,total,classifier){
  const base=5+Math.round(index/total*90);
  const span=Math.round(90/total);
  setStatus(`${index+1}/${total} 사진 준비 중…`,base);
  const blob=await prepareImage(file);

  let labels=[],modelError="",text="",ocrError="";
  if(classifier){
    setStatus(`${index+1}/${total} 사진 분류 중…`,base+Math.round(span*.2));
    const url=URL.createObjectURL(blob);
    try{labels=(await classifier(url)).slice(0,5);}catch(e){modelError=e.message||String(e);}
    finally{URL.revokeObjectURL(url);}
  }
  ocrBase=base+Math.round(span*.4);ocrSpan=Math.round(span*.55);
  try{text=await runOCR(blob);}catch(e){ocrError=e.message||String(e);}

  const hints=equipmentHints(labels,text);
  const plate=parseNameplate(text);
  let parts=[];
  if(classifier&&labels.length){try{parts=await findParts(blob,classifier,labels,index,total);}catch{}}

  const card=document.createElement("article");card.className="resultCard";

  // 1) 큰 사진 + 화살표 명칭
  try{
    const cv=await drawAnnotated(blob,parts);cv.className="annot";cv.title="탭하면 크게 보기";
    cv.onclick=()=>openBig(cv);card.append(cv);
    const bar=document.createElement("div");bar.className="annotBar";
    bar.innerHTML=`<span class="muted">${parts.length?"사진을 탭하면 크게 볼 수 있습니다.":"표시할 설비 부위를 찾지 못했습니다."}</span>`;
    const sv=document.createElement("button");sv.type="button";sv.className="small";sv.textContent="이미지 저장";
    sv.onclick=()=>cv.toBlob(bl=>{const a=document.createElement("a");a.href=URL.createObjectURL(bl);a.download=`설비_${file.name.replace(/\.[^.]+$/,"")}.jpg`;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),1000);},"image/jpeg",.92);
    bar.append(sv);card.append(bar);
  }catch{}

  // 2) 제목·분류 후보
  const title=document.createElement("div");
  title.innerHTML=`<h3>${escapeHtml(hints.name)}</h3><div class="muted">${escapeHtml(file.name)}</div>`
    +labels.map(x=>`<span class="tag">${escapeHtml(x.label)} ${Math.round(x.score*100)}%</span>`).join("");
  card.append(title);

  // 3) 부위별 명칭·설명
  if(parts.length){
    const h=document.createElement("h4");h.textContent="부위별 명칭 · 설명";card.append(h);
    const ul=document.createElement("ul");ul.className="partList";
    ul.innerHTML=parts.map(p=>{
      const g=p.g!=null?GROUPS[p.g]:null;
      const desc=EQUIP_DESC[p.label]||(g?g.desc:"");
      return `<li><b>${p.n}. ${escapeHtml(p.label)}</b> <span class="muted">${Math.round(p.score*100)}% · ${posName(p.x,p.y)}</span>`
        +(desc?`<p>${escapeHtml(desc)}</p>`:"")+(g?`<p><b>점검:</b> ${escapeHtml(g.maint)}</p>`:"")+`</li>`;
    }).join("");
    card.append(ul);
  }

  let html=`<h4>설비 정보 참고</h4><p>${escapeHtml(hints.desc)}</p><p><b>점검 참고:</b> ${escapeHtml(hints.maint)}</p>`;
  if(plate.length){
    html+=`<h4>명판 추정 항목 <span class="muted">(OCR 기반 · 원본 대조 필수)</span></h4><dl class="plate">`
      +plate.map(r=>`<dt>${escapeHtml(r[0])}</dt><dd>${escapeHtml(r[1])}</dd>`).join("")+`</dl>`;
  }
  if(!plate.length) html+=`<p class="muted">명판 항목을 찾지 못했습니다. <button type="button" class="textButton guideLink" data-guide>촬영 요령 보기</button></p>`;
  html+=`<h4>명판 OCR 결과</h4><div class="ocr">${escapeHtml(text||(ocrError?"문자 인식에 실패했습니다.":"인식된 문자가 없습니다. 명판을 가까이에서 선명하게 촬영해 주세요."))}</div>`;
  if(!classifier) html+=`<p class="muted">AI 모델 연결 실패로 OCR만 수행했습니다.</p>`;
  if(modelError) html+=`<p class="muted">AI 분류 오류: ${escapeHtml(modelError)} · OCR 결과는 별도로 표시했습니다.</p>`;
  if(ocrError) html+=`<p class="muted">OCR 오류: ${escapeHtml(ocrError)}</p>`;
  html+=`<p class="muted">※ AI 분류와 화살표 위치는 참고용이며, 실제 설비명·사양을 확정하지 않습니다.</p>`;
  card.insertAdjacentHTML("beforeend",html);
  $("results").append(card);

  saveHistory({date:new Date().toLocaleString("ko-KR"),file:file.name,name:hints.name,ocr:text,labels:labels.map(x=>x.label).join("; "),parts:parts.map(p=>`${p.n}.${p.label}(${posName(p.x,p.y)})`).join("; "),plate:plate.map(r=>`${r[0]}:${r[1]}`).join("; ")});
}

$("analyzeBtn").onclick=async()=>{
  if(busy||!files.length)return;
  busy=true;$("analyzeBtn").disabled=true;
  const batch=[...files]; // 분석 중 선택 변경 방지
  $("results").innerHTML="";$("emptyResult").hidden=true;notice("");
  try{
    setStatus("AI 분석 엔진 연결 중…",3);
    let classifier=null;
    try{classifier=await getClassifier();}
    catch{setStatus("AI 모델 연결 실패. OCR 분석은 계속 진행합니다.",10);}
    let ok=0,fail=0;
    for(let i=0;i<batch.length;i++){
      try{await analyzeOne(batch[i],i,batch.length,classifier);ok++;}
      catch(e){
        fail++;
        const d=document.createElement("article");d.className="resultCard";
        d.innerHTML=`<h3>분석 실패</h3><div class="muted">${escapeHtml(batch[i].name)}</div><p>${escapeHtml(e.message||String(e))}</p>`;
        $("results").append(d);
      }
    }
    setStatus(fail?`분석 완료 (성공 ${ok}장 · 실패 ${fail}장)`:"분석이 완료되었습니다.",100);
  }catch(e){setStatus(`분석 중 오류: ${e.message||e}`,100);}
  finally{await terminateOcr();busy=false;renderPreviews();}
};

/* ---------- 기록 ---------- */
function getHistory(){try{const h=JSON.parse(localStorage.getItem(HISTORY_KEY)||"[]");return Array.isArray(h)?h:[];}catch{return[];}}
function saveHistory(item){
  const h=getHistory();h.unshift(item);
  let list=h.slice(0,HISTORY_MAX);
  for(let n=0;n<4;n++){ // 저장 용량 초과 시 오래된 기록부터 줄여 재시도
    try{localStorage.setItem(HISTORY_KEY,JSON.stringify(list));break;}
    catch{list=list.slice(0,Math.max(1,Math.floor(list.length/2)));if(n===3)notice("기록을 저장하지 못했습니다. 브라우저 저장 공간을 확인하세요.");}
  }
  renderHistory();
}
function renderHistory(){
  const h=getHistory();
  $("history").innerHTML=h.length?h.slice(0,20).map(x=>`<div class="historyItem"><b>${escapeHtml(x.name)}</b><span class="muted">${escapeHtml(x.date)} · ${escapeHtml(x.file)}</span></div>`).join("")+(h.length>20?`<div class="muted historyMore">최근 20건 표시 · 전체 ${h.length}건은 CSV에 포함됩니다.</div>`:""):"저장된 기록이 없습니다.";
}
function csvCell(v){
  let s=String(v??"");
  if(/^[=+\-@\t\r]/.test(s)) s="'"+s; // 스프레드시트 수식 삽입 방지
  return `"${s.replace(/"/g,'""')}"`;
}
$("exportBtn").onclick=()=>{
  const h=getHistory();
  if(!h.length){notice("내보낼 기록이 없습니다.");return;}
  const rows=[["날짜","파일명","분석 후보","AI 분류","표시 부위","명판 추정 항목","OCR"],...h.map(x=>[x.date,x.file,x.name,x.labels,x.parts||"",x.plate||"",x.ocr])];
  const csv="\uFEFF"+rows.map(r=>r.map(csvCell).join(",")).join("\r\n");
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
  const d=new Date(),p=n=>String(n).padStart(2,"0");
  a.download=`설비분석기록_${d.getFullYear()}${p(d.getMonth()+1)}${p(d.getDate())}.csv`;
  document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$("clearHistoryBtn").onclick=()=>{
  if(confirm("저장된 분석 기록을 모두 삭제할까요?")){try{localStorage.removeItem(HISTORY_KEY);}catch{}renderHistory();}
};
renderHistory();

/* ---------- 모델 설정 / 촬영 가이드 ---------- */
$("modelSelect").value=settings.model;
$("customModel").value=settings.customId;
$("customModel").hidden=settings.model!=="custom";
$("modelSelect").onchange=e=>{setSetting("model",e.target.value);$("customModel").hidden=e.target.value!=="custom";};
$("customModel").onchange=e=>setSetting("customId",e.target.value.trim());
$("partsToggle").checked=settings.parts;
$("partsToggle").onchange=e=>setSetting("parts",e.target.checked);
const guide=$("guideDialog");let guideThen=null;
function openGuide(then){
  if(typeof guide.showModal!=="function"){then?.();return;}
  guideThen=then;$("guideStart").textContent=then?"촬영 시작":"확인";$("guideSkip").checked=settings.skipGuide;
  guide.showModal();
}
$("cameraBtn").onclick=()=>{if(busy)return;const go=()=>$("cameraInput").click();settings.skipGuide?go():openGuide(go);};
$("guideBtn").onclick=()=>openGuide(null);
$("results").addEventListener("click",e=>{if(e.target.closest("[data-guide]"))openGuide(null);});
$("guideClose").onclick=()=>{setSetting("skipGuide",$("guideSkip").checked);guideThen=null;guide.close();};
$("guideStart").onclick=()=>{setSetting("skipGuide",$("guideSkip").checked);const f=guideThen;guideThen=null;guide.close();f?.();};

/* ---------- 앱 설치 ---------- */
let deferredPrompt=null;
if(matchMedia("(display-mode: standalone)").matches){$("installPanel").hidden=true;}
window.addEventListener("beforeinstallprompt",e=>{e.preventDefault();deferredPrompt=e;$("installBtn").hidden=false;$("installMsg").textContent="설치할 수 있습니다. 아래 버튼을 눌러 주세요.";});
window.addEventListener("appinstalled",()=>{deferredPrompt=null;$("installBtn").hidden=true;$("installMsg").textContent="설치되었습니다. 홈 화면/앱 목록에서 실행하세요.";});
$("installBtn").onclick=async()=>{if(!deferredPrompt)return;deferredPrompt.prompt();try{await deferredPrompt.userChoice;}catch{}deferredPrompt=null;$("installBtn").hidden=true;};
setTimeout(()=>{if(!deferredPrompt&&!$("installPanel").hidden)$("installMsg").textContent="설치 버튼이 나타나지 않았습니다. '설치 점검'을 눌러 원인을 확인하세요.";},4000);
$("diagBtn").onclick=async()=>{
  const out=[],ok=(c,t)=>out.push(`${c?"✅":"❌"} ${t}`);
  ok(isSecureContext,"HTTPS 보안 연결");
  const link=document.querySelector('link[rel=manifest]');let m=null;
  try{const r=await fetch(link.href,{cache:"no-store"});ok(r.ok,`manifest 응답 ${r.status}`);m=await r.json();}catch(e){ok(false,`manifest 읽기 실패: ${e.message}`);}
  let iconFail=false;
  if(m){
    ok(!!(m.name||m.short_name),"앱 이름");ok(!!m.start_url,`start_url: ${m.start_url}`);
    ok(["standalone","fullscreen","minimal-ui"].includes(m.display),`display: ${m.display}`);
    for(const ic of m.icons||[]){
      const src=new URL(ic.src,link.href).href;
      let st="?";try{st=(await fetch(src,{cache:"no-store"})).status;}catch{st="오류";}
      const info=await new Promise(res=>{const i=new Image();i.onload=()=>res(`${i.naturalWidth}x${i.naturalHeight}`);i.onerror=()=>res(null);i.src=src;});
      ok(info&&info===ic.sizes,`아이콘 ${ic.sizes} ${ic.purpose||""} → ${info||"불러오기 실패"} (HTTP ${st}) ${src.split("/").pop()}`);
      if(!info) iconFail=true;
    }
  }
  if("serviceWorker" in navigator){
    try{
      await navigator.serviceWorker.register("./sw.js");
      await Promise.race([navigator.serviceWorker.ready,new Promise((_,j)=>setTimeout(()=>j(new Error("활성화 대기 시간 초과")),4000))]);
      ok(true,"서비스워커 등록·활성화");
    }catch(e){ok(false,`서비스워커 실패: ${e.message}`);}
    ok(!!navigator.serviceWorker.controller,"서비스워커 제어 중 (아니면 한 번 새로고침)");
  }else ok(false,"서비스워커 미지원");
  ok(!!deferredPrompt,"설치 이벤트 수신");
  if(iconFail) out.push("\n※ 아이콘 파일이 없습니다(404). GitHub 저장소 최상위에 icon-192.png, icon-512.png, icon-maskable-512.png, icon.svg가 올라갔는지 확인하세요.");
  if(!deferredPrompt) out.push("\n※ 위 항목이 모두 ✅인데 이벤트가 없으면: 홈 화면·앱 목록에 '설비분석'이 이미 설치돼 있는지 확인하고 삭제 후 Chrome을 완전히 종료했다가 다시 열어 보세요. 급하면 Chrome 메뉴(⋮) → '설치 및 바로가기 만들기' → '바로가기 만들기'로 홈 화면 아이콘을 만들 수 있습니다.");
  const pre=$("diagOut");pre.hidden=false;pre.textContent=out.join("\n");
};

/* ---------- 서비스워커 / 업데이트 ---------- */
if("serviceWorker" in navigator&&location.protocol.startsWith("http")){
  window.addEventListener("load",()=>navigator.serviceWorker.register("./sw.js").catch(console.warn));
}
