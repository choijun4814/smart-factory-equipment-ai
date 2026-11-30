import { pipeline, env, AutoTokenizer, CLIPTextModelWithProjection, AutoProcessor, CLIPVisionModelWithProjection, RawImage } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";
import Tesseract from "https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.esm.min.js";

const BUILD = "0029";
const VERSION = "1.24.0";
const BUILD_STAMP = "2026-11-30 18:27 KST";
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
const DEFAULTS = {model:"clip",customId:"",skipGuide:false,parts:true,focus:true,assist:false};
function loadSettings(){try{return {...DEFAULTS,...JSON.parse(localStorage.getItem(SETTINGS_KEY)||"{}")};}catch{return {...DEFAULTS};}}
let settings = loadSettings();
function setSetting(k,v){settings[k]=v;try{localStorage.setItem(SETTINGS_KEY,JSON.stringify(settings));}catch{}}

$("buildTag").innerHTML = `BUILD ${BUILD}<br><small>${BUILD_STAMP}</small>`;
$("versionText").textContent = `v${VERSION} · BUILD ${BUILD} · ${BUILD_STAMP}`;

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
function normRows(a,n,D){const o=new Float32Array(n*D);for(let i=0;i<n;i++){let q=0;for(let k=0;k<D;k++)q+=a[i*D+k]**2;q=Math.sqrt(q)||1;for(let k=0;k<D;k++)o[i*D+k]=a[i*D+k]/q;}return o;}
const classifiers={};
function progressCb(p){
  if(p.status==="progress"&&Number.isFinite(p.progress)) setStatus(`AI 모델 다운로드 중… ${Math.round(p.progress)}%`,Math.round(p.progress)*.25);
  else if(p.status==="initiate") setStatus("AI 모델 파일 준비 중…",8);
}
async function loadClassifier(){
  env.allowLocalModels=false;env.allowRemoteModels=true;
  if(settings.model==="clip"){
    const meta=l=>({label:l.ko,g:l.g,t:l.t,d:l.d,m:l.m});
    try{ // 빠른 방식: 후보 문장 임베딩을 1회만 계산하고 이미지 조각마다 재사용
      const opt={dtype:"q8",progress_callback:progressCb};
      const tok=await AutoTokenizer.from_pretrained(CLIP_MODEL_ID);
      const tm=await CLIPTextModelWithProjection.from_pretrained(CLIP_MODEL_ID,opt);
      const proc=await AutoProcessor.from_pretrained(CLIP_MODEL_ID);
      const vm=await CLIPVisionModelWithProjection.from_pretrained(CLIP_MODEL_ID,opt);
      const {text_embeds}=await tm(tok(ALL.map(l=>`a photo of ${l.en}.`),{padding:true,truncation:true}));
      const D=text_embeds.dims[1],T=normRows(text_embeds.data,ALL.length,D);
      // 설비 전체와 세부 부위를 별도 후보군으로 비교해 후보 수로 인한 점수 희석을 줄인다.
      const EQUIP_SET=new Set(EQUIP.map(l=>l.ko));
      const EQUIP_IDX=ALL.map((l,i)=>EQUIP_SET.has(l.ko)?i:-1).filter(i=>i>=0);
      const PART_IDX=ALL.map((l,i)=>(l.t==="p"||l.t==="w")?i:-1).filter(i=>i>=0);
      const fn=async (url,scope="equipment")=>{
        const {image_embeds}=await vm(await proc(await RawImage.read(url)));
        const v=normRows(image_embeds.data,1,D);
        const ids=scope==="parts"?PART_IDX:scope==="all"?ALL.map((_,i)=>i):EQUIP_IDX;
        const rows=ids.map(i=>{let sum=0;for(let k=0;k<D;k++)sum+=v[k]*T[i*D+k];return {i,logit:sum*100};});
        const mx=Math.max(...rows.map(x=>x.logit)),ex=rows.map(x=>Math.exp(x.logit-mx)),tot=ex.reduce((p,q)=>p+q,0);
        return rows.map((r,j)=>({...meta(ALL[r.i]),score:ex[j]/tot})).sort((p,q)=>q.score-p.score).slice(0,8);
      };
      fn.fast=true;return fn;
    }catch(e){console.warn("CLIP 빠른 방식 실패, 파이프라인으로 대체",e);}
    const p=await pipeline("zero-shot-image-classification",CLIP_MODEL_ID,{progress_callback:progressCb});
    const EQUIP_SET=new Set(EQUIP.map(l=>l.ko));
    const fn=async (url,scope="equipment")=>{
      const choices=scope==="parts"?ALL.filter(l=>l.t==="p"||l.t==="w"):scope==="all"?ALL:ALL.filter(l=>EQUIP_SET.has(l.ko));
      const raw=await p(url,choices.map(l=>l.en),{hypothesis_template:"a photo of {}."});
      return raw.slice(0,8).map(x=>{
        const l=choices.find(q=>q.en===x.label);return l?{...meta(l),score:x.score}:{label:x.label,score:x.score};
      });
    };
    fn.fast=true;return fn;
  }
  if(settings.model==="custom"){
    if(!/^[\w.-]+\/[\w.-]+$/.test(settings.customId)) throw new Error("모델 ID 형식 오류 (예: 계정명/모델명)");
    const p=await pipeline("image-classification",settings.customId,{progress_callback:progressCb});
    return async url=>await p(url,{top_k:5});
  }
  const p=await pipeline("image-classification",MODEL_ID,{progress_callback:progressCb});
  return async url=>await p(url);
}
/* ---------- 부품 위치 검출 (OWL-ViT, 박스) ---------- */
const ASSIST_DETR_ID="Xenova/detr-resnet-50";
const ASSIST_CAPTION_ID="Xenova/vit-gpt2-image-captioning";
let assistDetrPromise=null, assistCaptionPromise=null;
function getAssistDetr(){
  if(!assistDetrPromise) assistDetrPromise=(async()=>{
    env.allowLocalModels=false;env.allowRemoteModels=true;
    return await pipeline("object-detection",ASSIST_DETR_ID,{progress_callback:progressCb});
  })().catch(e=>{assistDetrPromise=null;throw e;});
  return assistDetrPromise;
}
function getAssistCaption(){
  if(!assistCaptionPromise) assistCaptionPromise=(async()=>{
    env.allowLocalModels=false;env.allowRemoteModels=true;
    return await pipeline("image-to-text",ASSIST_CAPTION_ID,{progress_callback:progressCb});
  })().catch(e=>{assistCaptionPromise=null;throw e;});
  return assistCaptionPromise;
}
async function runAssistAI(blob){
  if(!settings.assist) return {objects:[],caption:"",errors:[]};
  const errors=[],objects=[];
  const url=URL.createObjectURL(blob);
  try{
    setStatus("보조 AI 객체 검출 중…",52);
    try{
      const det=await getAssistDetr();
      const out=await det(url,{threshold:0.55,top_k:10});
      for(const o of out||[]) objects.push({label:o.label,score:o.score,box:o.box});
    }catch(e){errors.push("객체 검출: "+(e.message||String(e)));}
    try{
      setStatus("보조 AI 이미지 설명 생성 중…",58);
      const cap=await getAssistCaption();
      const out=await cap(url,{max_new_tokens:30});
      const generated=Array.isArray(out)?out[0]?.generated_text||"":out?.generated_text||"";
      return {objects,caption:generated,errors};
    }catch(e){errors.push("이미지 설명: "+(e.message||String(e)));}
  }finally{URL.revokeObjectURL(url);}
  return {objects,caption:"",errors};
}
const OWL_ID="Xenova/owlvit-base-patch32";
let detectorPromise=null;
function getDetector(){
  if(!detectorPromise) detectorPromise=(async()=>{
    env.allowLocalModels=false;env.allowRemoteModels=true;
    return await pipeline("zero-shot-object-detection",OWL_ID,{progress_callback:progressCb});
  })().catch(e=>{detectorPromise=null;throw e;});
  return detectorPromise;
}
async function detectBoxes(blob){
  const det=await getDetector();
  const FOCUS=new Set(["교반기 모터·감속기","FRP·약품 탱크 본체","정량(계량) 펌프","전동기 본체","압력계","게이트·글로브 밸브","볼 밸브","체크 밸브","스트레이너","배관","배관 플랜지 이음","유량계·계측기","레벨 게이지·사이트글라스","사다리·난간","안내·경고 표지","전선관·케이블 트레이","펌프 베이스·받침대","단자함","누유·누수 흔적","녹·부식"]);
  const items=ALL.filter(l=>(l.t==="p"||l.t==="w")&&(settings.focus===false||FOCUS.has(l.ko)));
  const prompts=items.map(l=>l.en);
  const bmp=await createImageBitmap(blob);const W=bmp.width,H=bmp.height;bmp.close?.();
  const url=URL.createObjectURL(blob);
  let out;
  try{out=await det(url,prompts,{threshold:0.18,top_k:40,percentage:true});}finally{URL.revokeObjectURL(url);}
  return out.map(o=>{
    const it=items.find(l=>l.en===o.label);if(!it)return null;
    let {xmin,ymin,xmax,ymax}=o.box;
    if(Math.max(xmin,ymin,xmax,ymax)>1.5){xmin/=W;xmax/=W;ymin/=H;ymax/=H;}
    const cl=v=>Math.min(1,Math.max(0,v));
    xmin=cl(xmin);xmax=cl(xmax);ymin=cl(ymin);ymax=cl(ymax);
    const area=(xmax-xmin)*(ymax-ymin);
    if(area>0.45||area<0.0004)return null; // 사진 전체를 덮는 박스·너무 작은 박스 제외
    return {label:it.ko,score:o.score,x:(xmin+xmax)/2,y:(ymin+ymax)/2,g:it.g,t:it.t,d:it.d,m:it.m,box:[xmin,ymin,xmax,ymax]};
  }).filter(Boolean);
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
  return best?{name:best.name,desc:best.desc,maint:best.maint,gi:GROUPS.indexOf(best)}:{gi:null,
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
// [이름, 영문 프롬프트, 설명, 점검, 설비그룹(GROUPS 인덱스), 종류('' 부위 / 'w' 상태 이상)]
const PARTS=[
["펌프 케이싱","a pump casing volute housing","임펠러를 감싸 유체를 모아 토출구로 보내는 몸체입니다.","균열, 누설, 부식, 도장 상태를 확인하세요.",0,""],
["임펠러","a pump impeller","회전하며 유체에 에너지를 주는 날개 부품입니다.","마모, 침식, 이물 끼임, 진동을 확인하세요.",0,""],
["펌프 축","a rotating pump shaft","모터의 회전을 임펠러에 전달하는 축입니다.","휨, 마모, 축 슬리브 상태를 확인하세요.",0,""],
["커플링","a shaft coupling between motor and pump","모터 축과 펌프 축을 연결해 동력을 전달합니다.","정렬, 고무 요소 마모, 볼트 체결을 확인하세요.",0,""],
["커플링 가드","a coupling guard cover","회전부 접촉을 막는 보호 덮개입니다.","변형·탈락 없이 고정됐는지 확인하세요.",0,""],
["베어링 하우징","a bearing housing","축을 지지하는 베어링을 감싸는 부위입니다.","과열, 소음, 윤활유 양과 누유를 확인하세요.",0,""],
["메커니컬 실·패킹","a mechanical seal or gland packing stuffing box","축이 케이싱을 통과하는 곳의 누설을 막는 실링부입니다.","누설량, 마모, 과열을 확인하세요.",0,""],
["흡입·토출 플랜지","a pipe flange on a pump suction or discharge","펌프와 배관을 볼트로 연결하는 접합부입니다.","볼트 체결, 가스켓 누설을 확인하세요.",0,""],
["급유구·오일 게이지","an oil level sight glass or oil filler cap","윤활유 주입구와 유량 확인창입니다.","유량과 오일 색(탁함, 수분)을 확인하세요.",0,""],
["드레인 플러그","a drain plug","내부 액체를 배출하는 마개입니다.","누설과 체결 상태를 확인하세요.",0,""],
["펌프 베이스·받침대","a steel base plate or pedestal under machinery","펌프와 모터를 바닥에 고정하는 받침대입니다.","균열, 부식, 앵커 볼트 풀림을 확인하세요.",0,""],
["전동기 본체","an electric motor body with cooling fins","전기를 회전력으로 바꾸는 모터의 몸체입니다.","표면 온도, 진동, 소음을 확인하세요.",0,""],
["모터 냉각팬 커버","a motor fan cover","모터 뒤쪽 냉각팬을 보호하며 공기를 통과시킵니다.","먼지 막힘, 변형을 확인하세요.",0,""],
["단자함","a motor terminal box junction box","전원선을 모터에 연결하는 함입니다.","덮개 밀폐, 케이블 인입부, 단자 변색을 확인하세요.",2,""],
["게이트·글로브 밸브","a gate valve or globe valve with handwheel","핸들을 돌려 유로를 열고 닫는 밸브입니다.","스템 누설, 핸들 작동, 패킹 상태를 확인하세요.",1,""],
["볼 밸브","a ball valve with lever handle","레버를 90도 돌려 개폐하는 밸브입니다.","누설, 레버 작동, 개폐 위치를 확인하세요.",1,""],
["체크 밸브","a check valve","유체가 한 방향으로만 흐르게 하는 밸브입니다.","역류, 소음, 누설을 확인하세요.",1,""],
["스트레이너","a pipe strainer filter","유체 속 이물질을 걸러내는 필터입니다.","막힘, 차압, 청소 주기를 확인하세요.",1,""],
["압력계","a pressure gauge dial","내부 압력을 표시하는 계기입니다.","지침 위치, 유리 파손, 교정 시기를 확인하세요.",1,""],
["배관","an industrial pipe","유체를 이송하는 관입니다.","부식, 누설, 지지대 상태를 확인하세요.",1,""],
["배관 플랜지 이음","a bolted pipe flange joint","배관을 볼트로 연결하는 접합부입니다.","볼트 체결, 가스켓 누설을 확인하세요.",1,""],
["엘보·티 피팅","a pipe elbow or tee fitting","배관의 방향을 바꾸거나 분기하는 연결 부품입니다.","누설과 부식을 확인하세요.",1,""],
["유량계·계측기","a flow meter or instrument on a pipe","유량 등을 측정하는 기기입니다.","표시값, 배선, 설치 상태를 확인하세요.",1,""],
["배관 지지대","a pipe support bracket","배관의 무게와 진동을 받치는 지지대입니다.","풀림, 부식, 처짐을 확인하세요.",1,""],
["감속기","a gearbox speed reducer","회전 속도를 낮추고 힘을 키우는 장치입니다.","오일 누유, 소음, 과열을 확인하세요.",3,""],
["풀리·벨트","a pulley with drive belt","벨트로 동력을 전달하는 부품입니다.","장력, 균열, 정렬을 확인하세요.",3,""],
["체인·스프로킷","a chain and sprocket","체인으로 동력을 전달하는 부품입니다.","늘어짐, 마모, 급유를 확인하세요.",3,""],
["베어링","a rolling bearing","회전축을 지지하고 마찰을 줄이는 부품입니다.","소음, 발열, 그리스 상태를 확인하세요.",3,""],
["제어반 도어","an electrical control cabinet door","제어 기기가 들어 있는 함의 문입니다.","밀폐, 잠금, 내부 먼지·습기를 확인하세요.",2,""],
["푸시버튼·스위치","an industrial push button or selector switch","설비 기동·정지를 조작하는 부품입니다.","파손, 표시 문구, 동작을 확인하세요.",2,""],
["전선·케이블","electrical cables and wires","전원·신호를 전달하는 선입니다.","피복 손상, 열화, 고정 상태를 확인하세요.",2,""],
["전선관·케이블 트레이","an electrical conduit or cable tray","케이블을 보호하고 정리하는 관·받침입니다.","파손, 부식, 고정 상태를 확인하세요.",2,""],
["컨베이어 롤러","a conveyor roller","제품을 굴려 이송하는 롤러입니다.","회전 걸림, 마모, 베어링 소음을 확인하세요.",4,""],
["로봇 팔 관절","an industrial robot arm joint","로봇 팔을 움직이는 회전 관절입니다.","누유, 케이블 손상, 이상 소음을 확인하세요.",5,""],
["스핀들·공구","a machine tool spindle with cutting tool","공구를 고속 회전시켜 가공하는 부위입니다.","진동, 공구 마모, 냉각수 상태를 확인하세요.",6,""],
["탱크 맨홀·노즐","a tank manhole or nozzle","탱크 내부 출입구와 배관 연결구입니다.","볼트 체결, 가스켓 누설, 부식을 확인하세요.",7,""],
["안전밸브","a safety relief valve","설정 압력을 넘으면 자동으로 배출하는 밸브입니다.","검사 기한, 누설, 배출구 막힘을 확인하세요.",7,""],
["공압·유압 호스","a hydraulic or pneumatic hose","압축 공기·작동유를 전달하는 호스입니다.","균열, 부풀음, 접속부 누설을 확인하세요.",8,""],
["솔레노이드 밸브","a solenoid valve","전기 신호로 공압·유압 유로를 전환하는 밸브입니다.","코일 발열, 누설, 배선 상태를 확인하세요.",8,""],
["볼트·너트","a hex bolt and nut","부품을 체결하는 부품입니다.","풀림, 녹, 나사산 노출, 풀림 방지 표시선을 확인하세요.",null,""],
["스터드·나사산","a threaded stud rod","양쪽에 나사산이 있는 체결 막대입니다.","나사산 손상과 부식을 확인하세요.",null,""],
["가스켓·실링부","a gasket sealing joint","접합면 누설을 막는 부분입니다.","삐져나옴, 경화, 누설 흔적을 확인하세요.",null,""],
["용접부","a weld seam","금속을 접합한 부분입니다.","균열, 기공, 부식을 확인하세요.",null,""],
["안내·경고 표지","a safety warning label sticker","주의·방향·안전 정보를 알려주는 표지입니다.","훼손·탈락 없이 읽히는지 확인하세요.",null,""],
["사다리·난간","a ladder or handrail on industrial equipment","작업자 접근과 추락 방지용 구조물입니다.","변형, 부식, 고정 상태를 확인하세요.",null,""],
["누유·누수 흔적","oil or water leaking and pooled liquid","액체가 새어 나온 흔적입니다.","새는 위치를 찾아 원인(실, 가스켓, 균열)을 확인하세요.",null,"w"],
["녹·부식","rust and corrosion on metal","금속 표면이 산화·부식된 부분입니다.","부식 범위와 깊이를 확인하고 도장·교체를 검토하세요.",null,"w"],
["오일 얼룩·오염","oil stain and dirty grease buildup","오일·그리스·먼지가 쌓인 부분입니다.","누유 여부를 확인하고 청소 후 재점검하세요.",null,"w"],
["균열·파손","a crack or broken damaged part","부품이 갈라지거나 깨진 부분입니다.","사용 가능 여부를 판단하고 교체를 검토하세요.",null,"w"],
["교반기 모터·감속기","a mixer agitator motor mounted on top of a tank","탱크 위에 설치되어 내부 교반 날개를 돌리는 모터입니다.","진동, 소음, 감속기 오일 누유, 고정 볼트를 확인하세요.",7,""],
["FRP·약품 탱크 본체","a large cylindrical fiberglass FRP chemical storage tank","약품·용액을 저장·혼합하는 원통형 탱크입니다.","균열, 변색, 누액 흔적, 하부 받침 상태를 확인하세요.",7,""],
["정량(계량) 펌프","a metering dosing pump with motor and gearbox","약품을 일정량씩 주입하는 왕복식 펌프입니다.","토출량, 다이어프램 누설, 오일량, 모터 발열을 확인하세요.",0,""],
["레벨 게이지·사이트글라스","a level gauge sight glass tube on a tank","탱크 액위를 눈으로 확인하는 관입니다.","오염, 파손, 액위 표시를 확인하세요.",7,""],
["도장 벗겨짐","peeling paint","도장이 벗겨진 부분입니다.","부식 진행 여부를 확인하고 재도장을 검토하세요.",null,"w"]
];
// CLIP 후보 전체: 설비(e) + 부위(p) + 상태 이상(w) + 설비 아님(n)
const ALL=[
  ...EQUIP.map(e=>({ko:e.ko,en:e.en,g:e.g,t:NON_EQUIP.has(e.ko)?"n":"e",d:EQUIP_DESC[e.ko]||"",m:""})),
  ...PARTS.map(([ko,en,d,m,g,t])=>({ko,en,d,m,g,t:t||"p"}))
];
const iou=(a,b)=>{const ix=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0])),iy=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1])),i=ix*iy,u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i;return u>0?i/u:0;};
const posName=(x,y)=>((y<.38?"위쪽":y>.62?"아래쪽":"")+" "+(x<.38?"왼쪽":x>.62?"오른쪽":"")).trim()||"중앙";
async function findParts(blob,classifier,top,index,total){
  const isClip=settings.model==="clip";
  const cands=[];
  const HIDDEN=new Set(["임펠러","펌프 축","스핀들·공구","메커니컬 실·패킹","베어링 하우징","로봇 팔 관절"]); // 겉에서 잘 안 보이는 내부 부위
  const MAXN={"사다리·난간":1,"배관":2,"전선관·케이블 트레이":1,"안내·경고 표지":1,"압력계":3,"게이트·글로브 밸브":3};
  const add=(l,x,y)=>{
    if(!l)return;
    if(l.score<0.20)return;
    if(HIDDEN.has(l.label)&&l.score<0.45)return; // 내부 부위는 확신이 높을 때만 표시
    cands.push({label:l.label,score:l.score,x,y,g:l.g,t:l.t,d:l.d,m:l.m});
  };
  let usedOwl=false;
  if(isClip&&settings.parts){
    try{
      setStatus(`${index+1}/${total} 부품 위치 검출 중… (OWL-ViT)`,ocrBase+ocrSpan);
      const bx=await detectBoxes(blob);
      for(const b of bx){
        if(HIDDEN.has(b.label)&&b.score<0.3)continue;
        if(b.score<0.20)continue;
        cands.push(b);
      }
      usedOwl=cands.length>=3;
      if(!usedOwl)cands.length=0;
    }catch(e){console.warn("OWL 검출 실패, 격자 분석으로 대체",e);}
  }
  if(isClip&&settings.parts&&!usedOwl){
    const bmp=await createImageBitmap(blob);
    const grids=classifier.fast?[[5,.3],[4,.34],[3,.5],[2,.7]]:[[3,.46]]; // 빠른 방식이면 더 촘촘히
    const regions=[];
    for(const [n,sz] of grids){
      const pos=Array.from({length:n},(_,i)=>sz/2+i*(1-sz)/(n-1));
      for(const cy of pos)for(const cx of pos)regions.push([cx,cy,sz]);
    }
    for(let i=0;i<regions.length;i++){
      const [cx,cy,sz]=regions[i];
      setStatus(`${index+1}/${total} 세부 부위 분석 중… (${i+1}/${regions.length})`,ocrBase+ocrSpan);
      try{
        const w=bmp.width*sz,h=bmp.height*sz,k=Math.min(1,320/Math.max(w,h));
        const c=document.createElement("canvas");c.width=Math.max(8,Math.round(w*k));c.height=Math.max(8,Math.round(h*k));
        c.getContext("2d").drawImage(bmp,cx*bmp.width-w/2,cy*bmp.height-h/2,w,h,0,0,c.width,c.height);
        const bl=await new Promise(r=>c.toBlob(r,"image/jpeg",0.9));
        const u=URL.createObjectURL(bl);
        try{const r=await classifier(u,"parts");add(r.find(l=>l.t==="p"||l.t==="w"),cx,cy);}finally{URL.revokeObjectURL(u);}
      }catch{}
    }
    bmp.close?.();
  }else if(!isClip) add(top[0],.5,.5);
  // 부품이 검출되지 않으면 임의로 사진 중앙에 부품 표식을 만들지 않는다.
  cands.sort((a,b)=>b.score-a.score);
  const picked=[];
  for(const c of cands){
    if(picked.length>=12)break;
    if(picked.filter(p=>p.label===c.label).length>=(MAXN[c.label]||2))continue;
    if(c.box&&picked.some(p=>p.box&&iou(p.box,c.box)>0.5))continue;
    if(picked.some(p=>Math.hypot(p.x-c.x,p.y-c.y)<(c.box?(p.label===c.label?.12:.05):(p.label===c.label?.3:.1))))continue;
    picked.push(c);
  }
  return picked.map((p,i)=>({...p,n:i+1}));
}
/* ---------- 부품 직접 추가 (사진 위에 박스 그리기) ---------- */
async function openAddDialog(file,opts,onAdd,preset){
  const dlg=$("addDialog"),cv=$("addCanvas"),sel=$("addSel"),ctx=cv.getContext("2d");
  const bmp=await createImageBitmap(file);
  const W=Math.min(1200,bmp.width),H=Math.round(bmp.height*W/bmp.width);
  cv.width=W;cv.height=H;
  const base=document.createElement("canvas");base.width=W;base.height=H;base.getContext("2d").drawImage(bmp,0,0,W,H);bmp.close?.();
  sel.innerHTML=`<option value="">부품 이름 선택…</option>`+opts.map((l,k)=>`<option value="${k}">${escapeHtml(l.ko)}</option>`).join("");
  let r=null,st=null;
  $("addName").value=preset||"";
  const draw=()=>{ctx.drawImage(base,0,0);if(r){ctx.strokeStyle="#000";ctx.lineWidth=Math.max(6,W*.008);ctx.strokeRect(r[0]*W,r[1]*H,(r[2]-r[0])*W,(r[3]-r[1])*H);ctx.strokeStyle="#ffd400";ctx.lineWidth=Math.max(3,W*.004);ctx.strokeRect(r[0]*W,r[1]*H,(r[2]-r[0])*W,(r[3]-r[1])*H);}};
  const pt=e=>{const b=cv.getBoundingClientRect();return [Math.min(1,Math.max(0,(e.clientX-b.left)/b.width)),Math.min(1,Math.max(0,(e.clientY-b.top)/b.height))];};
  cv.onpointerdown=e=>{e.preventDefault();cv.setPointerCapture(e.pointerId);st=pt(e);r=[...st,...st];draw();};
  cv.onpointermove=e=>{if(!st)return;const p=pt(e);r=[Math.min(st[0],p[0]),Math.min(st[1],p[1]),Math.max(st[0],p[0]),Math.max(st[1],p[1])];draw();};
  cv.onpointerup=()=>{st=null;};
  draw();
  $("addCancel").onclick=()=>dlg.close();
  $("addOk").onclick=()=>{
    const custom=$("addName").value.trim();
    if(!r||r[2]-r[0]<.01||r[3]-r[1]<.01||(sel.value===""&&!custom)){$("addHint").textContent="사진 위를 드래그해 박스를 그리고, 이름을 입력하거나 선택하세요.";return;}
    const l=custom?(opts.find(q=>q.ko===custom)||{ko:custom,g:null,t:"p"}):opts[+sel.value];
    onAdd({label:l.ko,score:1,x:(r[0]+r[2])/2,y:(r[1]+r[3])/2,g:l.g,t:l.t,d:l.d,m:l.m,box:[...r],fixed:true});
    dlg.close();
  };
  $("addHint").textContent="사진 위를 손가락으로 드래그해 부품을 감싸는 박스를 그리세요.";
  dlg.showModal();
}
async function exportYolo(file,parts,opts){
  const base=file.name.replace(/\.[^.]+$/,"").replace(/[^\w가-힣-]+/g,"_");
  const bmp=await createImageBitmap(file);bmp.close?.();
  const lines=parts.map(p=>{
    const k=opts.findIndex(l=>l.ko===p.label);if(k<0)return null;
    const [a,b,c,d]=p.box||[Math.max(0,p.x-.1),Math.max(0,p.y-.1),Math.min(1,p.x+.1),Math.min(1,p.y+.1)];
    return `${k} ${((a+c)/2).toFixed(6)} ${((b+d)/2).toFixed(6)} ${(c-a).toFixed(6)} ${(d-b).toFixed(6)}`;
  }).filter(Boolean);
  const dl=(blob,name)=>{const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),2000);};
  dl(file,`${base}.jpg`);
  await new Promise(r=>setTimeout(r,400));
  dl(new Blob([lines.join("\n")+"\n"],{type:"text/plain"}),`${base}.txt`);
  await new Promise(r=>setTimeout(r,400));
  dl(new Blob([opts.map(l=>l.ko).join("\n")+"\n"],{type:"text/plain"}),"classes.txt");
}
function drawArrow(x,x1,y1,x2,y2,fs,color="#ffd400"){
  const ang=Math.atan2(y2-y1,x2-x1),hl=fs*.9;
  const ex=x2-Math.cos(ang)*fs*.35,ey=y2-Math.sin(ang)*fs*.35;
  for(const [col,lw] of [["rgba(0,0,0,.75)",fs*.34],[color,fs*.18]]){
    x.strokeStyle=col;x.fillStyle=col;x.lineWidth=lw;x.lineCap="round";x.lineJoin="round";
    x.beginPath();x.moveTo(x1,y1);x.lineTo(ex,ey);x.stroke();
    x.beginPath();x.moveTo(ex,ey);
    x.lineTo(ex-hl*Math.cos(ang-.45),ey-hl*Math.sin(ang-.45));
    x.lineTo(ex-hl*Math.cos(ang+.45),ey-hl*Math.sin(ang+.45));x.closePath();x.fill();
  }
}
async function drawAnnotated(blob,parts){
  const bmp=await createImageBitmap(blob);
  const W=Math.min(2400,bmp.width),H=Math.round(bmp.height*W/bmp.width);
  const c=document.createElement("canvas");c.width=W;c.height=H;
  const x=c.getContext("2d");x.drawImage(bmp,0,0,W,H);bmp.close?.();
  const fs=Math.max(15,Math.round(W*(parts.length>6?.034:.042))),pad=Math.round(fs*.45),bh=fs+pad*2;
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
    if(it.box){const [a,b,c2,d]=it.box,col=it.t==="w"?"#ff5252":"#ffd400";
      x.strokeStyle="rgba(0,0,0,.7)";x.lineWidth=fs*.2;x.strokeRect(a*W,b*H,(c2-a)*W,(d-b)*H);
      x.strokeStyle=col;x.lineWidth=fs*.1;x.strokeRect(a*W,b*H,(c2-a)*W,(d-b)*H);}
  }
  for(const it of items){
    const ax=it.side==="L"?it.bx+it.w:it.bx,ay=it.by+bh/2;
    const col=it.t==="w"?"#ff5252":"#ffd400";
    drawArrow(x,ax,ay,it.tx,it.ty,fs,col);
    x.fillStyle="#fff";x.strokeStyle="#10243a";x.lineWidth=3;
    x.beginPath();x.arc(it.tx,it.ty,fs*.3,0,7);x.fill();x.stroke();
    x.fillStyle="rgba(16,36,58,.92)";x.strokeStyle=col;x.lineWidth=2.5;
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
  },"image/jpeg",.95);
}
$("bigClose").onclick=()=>$("bigDialog").close();
{let z=1;const apply=()=>{$("bigImg").style.width=(z*100)+"%";};
 $("bigZoomIn").onclick=()=>{z=Math.min(4,z+.5);apply();};
 $("bigZoomOut").onclick=()=>{z=Math.max(1,z-.5);apply();};
 $("bigImg").ondblclick=()=>{z=z>1?1:2.5;apply();};
 $("bigDialog").addEventListener("close",()=>{z=1;apply();});}

/* ---------- 사진 1장 분석 ---------- */
/* ---------- 설비 분류 체계 (대분류 → 소분류 → 세부 부품) ---------- */
const TAXONOMY={
  "폐수처리설비":["노말펌프","정량펌프","교반기","약품 탱크","송풍기","배관·밸브"],
  "약품투입설비":["정량펌프","약품 탱크","교반기","배관·밸브"],
  "펌프설비":["노말펌프","수중펌프","정량펌프","진공펌프"],
  "송풍·공조설비":["송풍기","팬"],
  "탱크·저장설비":["FRP 탱크","스테인리스 탱크","약품 탱크"],
  "배관·밸브설비":["배관","밸브","계기류"],
  "전기·제어설비":["MCC 패널","인버터","제어반"],
  "기타":[]
};
const PART_TEMPLATES=[
  [/정량|계량/,["펌프 헤드","모터·감속기","스트로크 조절부","흡입 밸브","토출 밸브","압력계","배관","명판"]],
  [/펌프/,["펌프 본체","모터","커플링","커플링 가드","베이스·받침대","흡입 배관","토출 배관","압력계","밸브","명판","베어링 하우징","메커니컬 실"]],
  [/교반/,["교반기 모터","감속기","교반 축","임펠러","탱크 본체","명판"]],
  [/탱크/,["탱크 본체","맨홀","레벨 게이지","배관","사다리·난간","명판"]],
  [/송풍|팬/,["송풍기 본체","모터","벨트·풀리","벨트 커버","베이스·받침대","댐퍼","명판"]],
  [/배관|밸브|계기/,["배관","밸브","플랜지","압력계","유량계","지지대"]],
  [/MCC|인버터|제어반|패널/,["패널 본체","차단기","단자대","표시등","명판"]]
];
const GENERIC_PARTS=["본체","모터","배관","밸브","압력계","베이스·받침대","명판"];
const partTemplate=minor=>{for(const [re,l] of PART_TEMPLATES)if(re.test(minor))return l;return GENERIC_PARTS;};
const LAST_MAJOR_KEY="sfea_last_major";

/* ---------- 학습데이터 저장소 (IndexedDB: 사진 + 박스 + 분류를 한 묶음으로) ---------- */
const DB_NAME="sfea_dataset",DB_STORE="samples";
function dbOpen(){return new Promise((res,rej)=>{const r=indexedDB.open(DB_NAME,1);r.onupgradeneeded=()=>r.result.createObjectStore(DB_STORE,{keyPath:"id",autoIncrement:true});r.onsuccess=()=>res(r.result);r.onerror=()=>rej(r.error);});}
async function dbTx(mode,fn){const db=await dbOpen();return new Promise((res,rej)=>{const tx=db.transaction(DB_STORE,mode);const out=fn(tx.objectStore(DB_STORE));tx.oncomplete=()=>{db.close();res(out&&"result" in out?out.result:undefined);};tx.onerror=()=>{db.close();rej(tx.error);};tx.onabort=()=>{db.close();rej(tx.error);};});}
const dbPut=rec=>dbTx("readwrite",st=>st.put(rec));
const dbAll=()=>dbTx("readonly",st=>st.getAll());
const dbClear=()=>dbTx("readwrite",st=>st.clear());
async function refreshDatasetInfo(){
  if(typeof refreshStorageInfo==="function")refreshStorageInfo();
  const el=$("datasetInfo");if(!el)return;
  try{const rows=await dbAll();const boxes=rows.reduce((n,r)=>n+r.parts.length,0);
    const names=new Set();rows.forEach(r=>r.parts.forEach(p=>names.add(p.label)));
    const un=rows.filter(r=>r.unlabeled).length;el.textContent=rows.length?`담긴 사진 ${rows.length}장(미라벨 ${un}장) · 박스 ${boxes}개 · 부품 종류 ${names.size}개`:"아직 담긴 학습데이터가 없습니다. 분석 결과에서 '확인 완료 · 학습데이터에 담기'를 누르세요.";
  }catch{el.textContent="학습데이터 저장소를 사용할 수 없습니다.";}
}

/* ---------- ZIP 만들기 (무압축, 외부 라이브러리 없음) ---------- */
const CRC_T=(()=>{const t=new Uint32Array(256);for(let n=0;n<256;n++){let c=n;for(let k=0;k<8;k++)c=c&1?0xEDB88320^(c>>>1):c>>>1;t[n]=c>>>0;}return t;})();
const crc32=u8=>{let c=0xFFFFFFFF;for(let i=0;i<u8.length;i++)c=CRC_T[(c^u8[i])&255]^(c>>>8);return (c^0xFFFFFFFF)>>>0;};
function makeZip(files){
  const enc=new TextEncoder(),chunks=[],central=[];let off=0;
  const d=new Date(),dt=(((d.getFullYear()-1980)<<9)|((d.getMonth()+1)<<5)|d.getDate())&0xFFFF,tm=((d.getHours()<<11)|(d.getMinutes()<<5)|(d.getSeconds()>>1))&0xFFFF;
  for(const f of files){
    const nm=enc.encode(f.name),crc=crc32(f.data),sz=f.data.length;
    const lh=new DataView(new ArrayBuffer(30));
    lh.setUint32(0,0x04034b50,true);lh.setUint16(4,20,true);lh.setUint16(6,0x0800,true);lh.setUint16(8,0,true);lh.setUint16(10,tm,true);lh.setUint16(12,dt,true);
    lh.setUint32(14,crc,true);lh.setUint32(18,sz,true);lh.setUint32(22,sz,true);lh.setUint16(26,nm.length,true);lh.setUint16(28,0,true);
    chunks.push(new Uint8Array(lh.buffer),nm,f.data);
    const ch=new DataView(new ArrayBuffer(46));
    ch.setUint32(0,0x02014b50,true);ch.setUint16(4,20,true);ch.setUint16(6,20,true);ch.setUint16(8,0x0800,true);ch.setUint16(10,0,true);ch.setUint16(12,tm,true);ch.setUint16(14,dt,true);
    ch.setUint32(16,crc,true);ch.setUint32(20,sz,true);ch.setUint32(24,sz,true);ch.setUint16(28,nm.length,true);ch.setUint32(42,off,true);
    central.push(new Uint8Array(ch.buffer),nm);
    off+=30+nm.length+sz;
  }
  let cs=0;for(const c of central)cs+=c.length;
  const e=new DataView(new ArrayBuffer(22));
  e.setUint32(0,0x06054b50,true);e.setUint16(8,files.length,true);e.setUint16(10,files.length,true);e.setUint32(12,cs,true);e.setUint32(16,off,true);
  return new Blob([...chunks,...central,new Uint8Array(e.buffer)],{type:"application/zip"});
}
async function exportDataset(){
  const rows=await dbAll();
  if(!rows.length){alert("담긴 학습데이터가 없습니다.");return;}
  rows.sort((a,b)=>a.id-b.id);
  const names=[];const idOf=n=>{let k=names.indexOf(n);if(k<0){names.push(n);k=names.length-1;}return k;};
  const enc=new TextEncoder(),files=[];
  const meta=[["파일","대분류","소분류","설비명","원본파일","저장시각","박스수","부품목록"]];
  for(const r of rows){
    const base="s"+String(r.id).padStart(4,"0");
    if(r.unlabeled){files.push({name:`dataset/unlabeled/${base}.jpg`,data:new Uint8Array(await r.blob.arrayBuffer())});meta.push([base+".jpg",r.major,r.minor,r.equip||"",r.fileName,r.createdAt,0,"(미라벨)"]);continue;}
    const lines=r.parts.map(p=>{const [a,b,c,d]=p.box;return `${idOf(p.label)} ${((a+c)/2).toFixed(6)} ${((b+d)/2).toFixed(6)} ${(c-a).toFixed(6)} ${(d-b).toFixed(6)}`;});
    files.push({name:`dataset/${base}.jpg`,data:new Uint8Array(await r.blob.arrayBuffer())});
    files.push({name:`dataset/${base}.txt`,data:enc.encode(lines.join("\n")+"\n")});
    meta.push([base+".jpg",r.major,r.minor,r.equip||"",r.fileName,r.createdAt,r.parts.length,r.parts.map(p=>p.label).join("; ")]);
  }
  files.push({name:"dataset/classes.txt",data:enc.encode(names.join("\n")+"\n")});
  files.push({name:"dataset/meta.csv",data:enc.encode("\uFEFF"+meta.map(r=>r.map(csvCell).join(",")).join("\r\n"))});
  const blob=makeZip(files);
  const d=new Date(),p=n=>String(n).padStart(2,"0");
  const a=document.createElement("a");a.href=URL.createObjectURL(blob);
  a.download=`dataset_${d.getFullYear()}${p(d.getMonth()+1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}.zip`;
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),4000);
}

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
  let assist={objects:[],caption:"",errors:[]};
  if(settings.assist){
    try{assist=await runAssistAI(blob);}catch(e){assist.errors=[e.message||String(e)];}
  }

  const hints=equipmentHints(labels,text);
  const plate=parseNameplate(text);
  let parts=[];
  if(classifier&&labels.length){try{parts=await findParts(blob,classifier,labels,index,total);}catch{}}

  const card=document.createElement("article");card.className="resultCard";

  // 1) 큰 사진 + 화살표 명칭
  let cvEl=null;
  const redraw=async()=>{const n=await drawAnnotated(file,parts);n.className="annot";n.title="탭하면 크게 보기";n.onclick=()=>openBig(n);if(cvEl)cvEl.replaceWith(n);cvEl=n;return n;};
  try{
    const cv=await redraw();card.append(cv);
    const bar=document.createElement("div");bar.className="annotBar";
    bar.innerHTML=`<span class="muted">${parts.length?"사진을 탭하면 크게 볼 수 있습니다.":"표시할 설비 부위를 찾지 못했습니다."}</span>`;
    const sv=document.createElement("button");sv.type="button";sv.className="small";sv.textContent="이미지 저장";
    sv.onclick=()=>cvEl.toBlob(bl=>{const a=document.createElement("a");a.href=URL.createObjectURL(bl);a.download=`설비_${file.name.replace(/\.[^.]+$/,"")}.jpg`;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),1000);},"image/jpeg",.92);
    bar.append(sv);card.append(bar);
  }catch{}

  // 2) 제목·분류 후보
  const title=document.createElement("div");
  title.innerHTML=`<h3>${escapeHtml(hints.name)}</h3><div class="muted">${escapeHtml(file.name)}</div>`
    +labels.map(x=>`<span class="tag">${escapeHtml(x.label)} · 유사도 ${Math.round(x.score*100)}%</span>`).join("");
  card.append(title);

  // 3-0) 설비 분류 입력 (대분류 → 소분류) · 사람이 확인
  const cls={major:"",minor:"",equip:""};
  try{cls.major=localStorage.getItem(LAST_MAJOR_KEY)||"";}catch{}
  const clsBox=document.createElement("div");clsBox.className="clsBox";
  clsBox.innerHTML=`<h4>설비 분류 <span class="muted">(AI 제안 → 사람이 확인)</span></h4>
    <label>대분류<input class="clsMajor" list="dlMajor" placeholder="예: 폐수처리설비" autocomplete="off"></label>
    <label>소분류<input class="clsMinor" list="dlMinor" placeholder="예: 노말펌프" autocomplete="off"></label>
    <label>설비명·태그번호 (선택)<input class="clsEquip" placeholder="예: P-101 이송펌프" autocomplete="off"></label>
    <div class="chips aiChip"></div><div class="chips tmplBox"></div>`;
  const inMajor=clsBox.querySelector(".clsMajor"),inMinor=clsBox.querySelector(".clsMinor"),inEquip=clsBox.querySelector(".clsEquip");
  inMajor.value=cls.major;
  card.append(clsBox);

  // 3) 부위별 상세 명칭·설명
  const partOpts=ALL.filter(l=>l.t==="p"||l.t==="w");
  const addBtn=document.createElement("button");addBtn.type="button";addBtn.className="small addPartBtn";addBtn.textContent="＋ 부품 직접 추가 (박스 그리기)";
  addBtn.onclick=()=>openAddDialog(file,partOpts,async np=>{parts.push(np);await redraw();renderList();});
  card.append(addBtn);
  const listBox=document.createElement("div");card.append(listBox);
  const saveRow=document.createElement("div");saveRow.className="saveRow";card.append(saveRow);
  const saveBtn=document.createElement("button");saveBtn.type="button";saveBtn.className="primary";saveBtn.textContent="✅ 확인 완료 · 학습데이터에 담기";
  const saveMsg=document.createElement("p");saveMsg.className="muted";saveMsg.textContent="대분류·소분류를 입력하고 부품 이름과 박스를 확인한 뒤 눌러 주세요. 사진·박스·분류가 한 묶음으로 저장됩니다.";
  saveRow.append(saveBtn,saveMsg);
  const renderList=()=>{
    parts.forEach((p,i)=>p.n=i+1);
    listBox.innerHTML="";
    if(!parts.length)return;
    const h=document.createElement("h4");h.textContent=`부위별 상세 명칭 · 설명 (${parts.length}곳) — 틀리면 이름 변경/삭제`;listBox.append(h);
    const ul=document.createElement("ul");ul.className="partList";
    parts.forEach((p,i)=>{
      const g=p.g!=null?GROUPS[p.g]:null;
      const desc=p.d||EQUIP_DESC[p.label]||(g?g.desc:"");
      const chk=p.m||(g?g.maint:"");
      const li=document.createElement("li");if(p.t==="w")li.className="warnItem";
      li.innerHTML=`<b>${p.n}. ${escapeHtml(p.label)}</b>${p.fixed?" ✎":""} <span class="muted">유사도 ${Math.round(p.score*100)}% · ${posName(p.x,p.y)}${p.t==="w"?" · 상태 이상 후보":""}</span>`
        +(desc?`<p>${escapeHtml(desc)}</p>`:"")+(chk?`<p><b>점검:</b> ${escapeHtml(chk)}</p>`:"");
      const row=document.createElement("div");row.className="fixRow";
      const sel=document.createElement("select");
      sel.innerHTML=`<option value="">이름 변경…</option><option value="__c">✎ 직접 입력…</option>`+partOpts.map((l,k)=>`<option value="${k}">${escapeHtml(l.ko)}</option>`).join("");
      sel.onchange=async()=>{
        if(sel.value==="")return;
        if(sel.value==="__c"){const v=(prompt("부품 이름을 입력하세요","")||"").trim();if(!v){sel.value="";return;}Object.assign(p,{label:v,fixed:true});}
        else{const l=partOpts[+sel.value];Object.assign(p,{label:l.ko,g:l.g,t:l.t,d:l.d,m:l.m,fixed:true});}
        await redraw();renderList();refreshTmpl();
      };
      const del=document.createElement("button");del.type="button";del.className="small";del.textContent="✕ 삭제";
      del.onclick=async()=>{parts.splice(i,1);await redraw();renderList();};
      row.append(sel,del);li.append(row);ul.append(li);
    });
    listBox.append(ul);
  };
  renderList();
  // 분류 입력 동작: 소분류별 세부 부품 추천 칩, 학습데이터 담기
  const aiChip=clsBox.querySelector(".aiChip"),tmplBox=clsBox.querySelector(".tmplBox");
  const mkChip=(txt,fn,cls2)=>{const b=document.createElement("button");b.type="button";b.className="chip"+(cls2?" "+cls2:"");b.textContent=txt;b.onclick=fn;return b;};
  const refreshTmpl=()=>{
    tmplBox.innerHTML="";
    const minor=cls.minor.trim();if(!minor)return;
    const have=new Set(parts.map(p=>p.label));
    const h=document.createElement("div");h.className="muted chipHead";h.textContent=`'${minor}' 추천 세부 부품 — 누르면 사진에서 박스를 그려 추가`;tmplBox.append(h);
    partTemplate(minor).forEach(n=>tmplBox.append(mkChip((have.has(n)?"✓ ":"+ ")+n,()=>openAddDialog(file,partOpts,async np=>{parts.push(np);await redraw();renderList();refreshTmpl();},n),have.has(n)?"done":"")));
  };
  const fillMinorList=()=>{const dl=$("dlMinor");if(!dl)return;const m=TAXONOMY[inMajor.value.trim()]||[...new Set(Object.values(TAXONOMY).flat())];dl.innerHTML=m.map(x=>`<option value="${escapeHtml(x)}">`).join("");};
  inMajor.oninput=()=>{cls.major=inMajor.value;fillMinorList();};
  inMajor.onfocus=fillMinorList;inMinor.onfocus=fillMinorList;
  inMinor.oninput=()=>{cls.minor=inMinor.value;refreshTmpl();};
  {const pr=presetCls.get(file.name);if(pr){cls.major=pr.major;cls.minor=pr.minor;cls.equip=pr.equip;inMajor.value=pr.major;inMinor.value=pr.minor;inEquip.value=pr.equip;refreshTmpl();}}
  inEquip.oninput=()=>{cls.equip=inEquip.value;};
  if(hints&&hints.name&&hints.gi!=null){aiChip.append(mkChip(`AI 제안 소분류: ${hints.name} (누르면 적용)`,()=>{inMinor.value=hints.name;cls.minor=hints.name;refreshTmpl();},"ai"));}
  let savedId=null;
  saveBtn.onclick=async()=>{
    if(!cls.major.trim()||!cls.minor.trim()){alert("대분류와 소분류를 먼저 입력해 주세요.");return;}
    if(!parts.length){alert("저장할 부품이 없습니다. 부품을 추가하거나 확인해 주세요.");return;}
    try{
      const rec={createdAt:new Date().toLocaleString("ko-KR"),fileName:file.name,major:cls.major.trim(),minor:cls.minor.trim(),equip:cls.equip.trim(),blob,
        parts:parts.map(p=>({label:p.label,box:p.box||[Math.max(0,p.x-.1),Math.max(0,p.y-.1),Math.min(1,p.x+.1),Math.min(1,p.y+.1)]}))};
      if(savedId!=null)rec.id=savedId;
      savedId=await dbPut(rec);
      try{for(const u of (await dbAll()).filter(x=>x.unlabeled&&x.fileName===file.name))await dbTx("readwrite",st=>st.delete(u.id));}catch{}
      try{localStorage.setItem(LAST_MAJOR_KEY,cls.major.trim());}catch{}
      saveBtn.textContent="✔ 담김 · 수정 후 다시 누르면 덮어씀";
      saveMsg.textContent=`${cls.major.trim()} → ${cls.minor.trim()} · 부품 ${parts.length}개 저장됨`;
      refreshDatasetInfo();
    }catch(e){alert("저장 실패: "+(e.message||e));}
  };
  // 3-2) 이 설비의 일반 구성 부위(참고)
  if(hints.gi!=null){
    const seen=new Set(parts.map(p=>p.label));
    const ref=ALL.filter(l=>l.t==="p"&&l.g===hints.gi);
    if(ref.length){
      const det=document.createElement("details");det.className="refParts";
      det.innerHTML=`<summary>${escapeHtml(hints.name)} 일반 구성 부위 보기 (${ref.length})</summary><ul class="partList">`
        +ref.map(l=>`<li><b>${seen.has(l.ko)?"✓ ":""}${escapeHtml(l.ko)}</b><p>${escapeHtml(l.d)}</p><p><b>점검:</b> ${escapeHtml(l.m)}</p></li>`).join("")+`</ul>`;
      card.append(det);
    }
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
  if(settings.assist){
    html+=`<h4>보조 AI 분석</h4>`;
    if(assist.caption) html+=`<p><b>이미지 설명:</b> ${escapeHtml(assist.caption)}</p>`;
    if(assist.objects.length){
      html+=`<ul class="partList">`+assist.objects.map(o=>`<li><b>${escapeHtml(o.label)}</b> <span class="muted">${Math.round(o.score*100)}%</span></li>`).join("")+`</ul>`;
    }else if(!assist.caption) html+=`<p class="muted">보조 AI 결과가 없습니다.</p>`;
    if(assist.errors.length) html+=`<p class="muted">보조 AI 일부 오류: ${escapeHtml(assist.errors.join(" · "))}</p>`;
  }
  html+=`<p class="muted">※ AI 분류와 화살표 위치는 참고용이며, 실제 설비명·사양을 확정하지 않습니다.</p>`;
  card.insertAdjacentHTML("beforeend",html);
  $("results").append(card);

  saveHistory({date:new Date().toLocaleString("ko-KR"),file:file.name,name:hints.name,ocr:text,labels:labels.map(x=>x.label).join("; "),parts:parts.map(p=>`${p.n}.${p.label}(${posName(p.x,p.y)})`).join("; "),plate:plate.map(r=>`${r[0]}:${r[1]}`).join("; ")});
}

$("dsExportBtn").onclick=()=>exportDataset().catch(e=>alert("내보내기 실패: "+(e.message||e)));
$("dsClearBtn").onclick=async()=>{if(confirm("담아 둔 학습데이터를 모두 삭제할까요? (분석 기록은 유지됩니다)")){await dbClear();refreshDatasetInfo();}};
$("dlMajor").innerHTML=Object.keys(TAXONOMY).map(x=>`<option value="${escapeHtml(x)}">`).join("");
refreshDatasetInfo();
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
$("assistToggle").checked=!!settings.assist;
$("assistToggle").onchange=e=>setSetting("assist",e.target.checked);
$("customModel").onchange=e=>setSetting("customId",e.target.value.trim());
$("focusToggle").checked=settings.focus!==false;
$("focusToggle").onchange=e=>setSetting("focus",e.target.checked);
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


/* ---------- 썸네일 (목록을 가볍게: 긴 변 240px) ---------- */
const THUMB_MAX=240;
function thumbFromCanvas(src){const sc=Math.min(1,THUMB_MAX/Math.max(src.width,src.height));const c=document.createElement("canvas");c.width=Math.max(1,Math.round(src.width*sc));c.height=Math.max(1,Math.round(src.height*sc));c.getContext("2d").drawImage(src,0,0,c.width,c.height);return new Promise(r=>c.toBlob(r,"image/jpeg",0.7));}
async function makeThumb(blob){const bmp=await createImageBitmap(blob);const t=await thumbFromBitmap(bmp);bmp.close&&bmp.close();return t;}
function thumbFromBitmap(bmp){const sc=Math.min(1,THUMB_MAX/Math.max(bmp.width,bmp.height));const c=document.createElement("canvas");c.width=Math.max(1,Math.round(bmp.width*sc));c.height=Math.max(1,Math.round(bmp.height*sc));c.getContext("2d").drawImage(bmp,0,0,c.width,c.height);return new Promise(r=>c.toBlob(r,"image/jpeg",0.7));}

/* ---------- 선명도 판정 (라플라시안 분산) · 흐린 사진 자동 건너뛰기 ---------- */
const COL_BLUR_MIN=35; // 이 값보다 낮으면 흐린 사진으로 보고 저장하지 않음
function sharpnessOf(src){
  const sc=Math.min(1,480/Math.max(src.width,src.height));
  const w=Math.max(8,Math.round(src.width*sc)),h=Math.max(8,Math.round(src.height*sc));
  const c=document.createElement("canvas");c.width=w;c.height=h;
  const x=c.getContext("2d",{willReadFrequently:true});x.drawImage(src,0,0,w,h);
  const d=x.getImageData(0,0,w,h).data,g=new Float32Array(w*h);
  for(let i=0;i<w*h;i++)g[i]=.299*d[i*4]+.587*d[i*4+1]+.114*d[i*4+2];
  let l1=0,l2=0,n=0;
  for(let y=1;y<h-1;y++)for(let xx=1;xx<w-1;xx++){const i=y*w+xx,l=4*g[i]-g[i-1]-g[i+1]-g[i-w]-g[i+w];l1+=l;l2+=l*l;n++;}
  return l2/n-(l1/n)**2;
}
let colSkipped=0;

/* ---------- 촬영 수집 모드 (설비 목록 → 선택 → 연속 촬영 → 학습데이터 저장) ---------- */
const col=$("collectDialog"),LIST_KEY="sfea_equip_list",COL_RES=1920; // 촬영 해상도 고정(긴 변 1920px)
let colStream=null,colLast=null,colSel=null,colCounts={};
const presetCls=new Map();
const colMsg=m=>{$("colMsg").textContent=m||"";};
function getList(){try{const l=JSON.parse(localStorage.getItem(LIST_KEY)||"[]");return Array.isArray(l)?l:[];}catch{return[];}}
function saveList(l){try{localStorage.setItem(LIST_KEY,JSON.stringify(l));}catch{}}
const itemKey=i=>`${i.major||""}|${i.minor}|${i.equip||""}`;
function renderColList(){
  const box=$("colList"),list=getList();box.innerHTML="";
  if(!list.length){box.innerHTML='<span class="muted">목록이 비었습니다. "＋ 새 항목"이나 "기본 목록 채우기"로 먼저 만들어 주세요.</span>';return;}
  list.forEach(i=>{const b=document.createElement("button");b.type="button";const k=itemKey(i);b.className="it"+(k===colSel?" on":"");
    b.innerHTML=`${escapeHtml((i.major?i.major+" · ":"")+i.minor+(i.equip?" ("+i.equip+")":""))}<small>${colCounts[k]||0}장</small>`;
    b.onclick=()=>{colSel=k;setSetting("colSel",k);renderColList();colMsg("");};box.append(b);});
}
async function colRefresh(){
  try{const rows=await dbAll();colCounts={};rows.forEach(r=>{if(r.minor){const k=itemKey(r);colCounts[k]=(colCounts[k]||0)+1;}});
    const un=rows.filter(x=>x.unlabeled).sort((a,b)=>b.id-a.id);colLast=un[0]?un[0].id:null;
    const mb=rows.reduce((n,r)=>n+(r.blob?r.blob.size:0),0)/1048576;
    $("colCount").textContent=`${un.length}장 · ${mb.toFixed(0)}MB`;
    const t=$("colThumb");if(t.dataset.u)URL.revokeObjectURL(t.dataset.u);
    if(un[0]){const u=URL.createObjectURL(un[0].blob);t.dataset.u=u;t.style.backgroundImage=`url(${u})`;}else{t.dataset.u="";t.style.backgroundImage="";}
  }catch{}
  renderColList();
}
function colStop(){if(colStream){colStream.getTracks().forEach(t=>t.stop());colStream=null;}$("colVideo").srcObject=null;}
async function colStart(){
  if(!navigator.mediaDevices?.getUserMedia){alert("이 브라우저는 카메라 직접 촬영을 지원하지 않습니다. HTTPS 주소에서 Chrome으로 열어 주세요.");return;}
  col.showModal();colMsg("카메라 준비 중…");
  colSel=settings.colSel||null;$("colAddBox").hidden=getList().length>0;colRefresh();
  $("colBlurChk").checked=settings.colBlur!==false;colSkipped=0;
  try{
    colStream=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:"environment"},width:{ideal:COL_RES},height:{ideal:Math.round(COL_RES*0.75)}},audio:false});
    const v=$("colVideo");v.srcObject=colStream;await v.play().catch(()=>{});colMsg("");$("colShot").disabled=false;
  }catch{colMsg("카메라를 열 수 없습니다: 브라우저의 카메라 권한을 허용해 주세요.");$("colShot").disabled=true;}
}
async function colShoot(){
  const v=$("colVideo");if(!v.videoWidth)return;
  const it=getList().find(i=>itemKey(i)===colSel);
  if(!it){colMsg("위 목록에서 촬영할 설비 항목을 먼저 선택해 주세요.");return;}
  const sc=Math.min(1,COL_RES/Math.max(v.videoWidth,v.videoHeight));
  const cv=document.createElement("canvas");cv.width=Math.round(v.videoWidth*sc);cv.height=Math.round(v.videoHeight*sc);cv.getContext("2d").drawImage(v,0,0,cv.width,cv.height);
  if($("colBlurChk").checked){
    const sh=sharpnessOf(cv);
    if(sh<COL_BLUR_MIN){colSkipped++;navigator.vibrate?.([20,40,20]);colMsg(`흐려서 건너뜀 (선명도 ${Math.round(sh)}/${COL_BLUR_MIN} · 누적 ${colSkipped}장) · 초점을 맞춰 다시 찍어 주세요`);return;}
  }
  const blob=await new Promise(r=>cv.toBlob(r,"image/jpeg",0.92));if(!blob)return;
  const thumb=await thumbFromCanvas(cv);
  const d=new Date(),p=n=>String(n).padStart(2,"0");
  try{
    await dbPut({blob,thumb,parts:[],major:it.major||"",minor:it.minor,equip:it.equip||"",unlabeled:true,fileName:`capture_${d.getFullYear()}${p(d.getMonth()+1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}_${Math.floor(Math.random()*900+100)}.jpg`,createdAt:d.toISOString()});
    navigator.vibrate?.(30);colMsg("✔ 저장됨");setTimeout(()=>colMsg(""),600);
    await colRefresh();refreshDatasetInfo();
  }catch{colMsg("저장 실패: 저장 공간을 확인해 주세요.");}
}
function colAddItem(it){const l=getList();if(l.some(x=>itemKey(x)===itemKey(it)))return false;l.push(it);saveList(l);return true;}
$("colMajor").oninput=()=>{const m=TAXONOMY[$("colMajor").value.trim()]||[...new Set(Object.values(TAXONOMY).flat())];$("dlMinor").innerHTML=m.map(x=>`<option value="${escapeHtml(x)}">`).join("");};
$("colAddBtn").onclick=()=>{$("colAddBox").hidden=!$("colAddBox").hidden;if(!$("colAddBox").hidden)$("colMinor").focus();};
$("colAddCancel").onclick=()=>{$("colAddBox").hidden=true;};
$("colAddOk").onclick=()=>{
  const it={major:$("colMajor").value.trim(),minor:$("colMinor").value.trim(),equip:$("colEquip").value.trim()};
  if(!it.minor){colMsg("소분류(예: 노말펌프)를 입력해 주세요.");return;}
  if(!colAddItem(it))colMsg("이미 목록에 있는 항목입니다.");else colMsg("");
  colSel=itemKey(it);setSetting("colSel",colSel);$("colMinor").value="";$("colEquip").value="";$("colAddBox").hidden=true;renderColList();
};
$("colDefBtn").onclick=()=>{
  if(!confirm("기본 분류 체계의 모든 항목을 목록에 추가할까요? (이미 있는 항목은 건너뜁니다)"))return;
  let n=0;for(const [major,minors] of Object.entries(TAXONOMY))for(const minor of minors)if(colAddItem({major,minor,equip:""}))n++;
  colMsg(`${n}개 항목을 추가했습니다.`);renderColList();
};
$("colDelBtn").onclick=()=>{
  const l=getList(),it=l.find(i=>itemKey(i)===colSel);if(!it){colMsg("삭제할 항목을 먼저 선택해 주세요.");return;}
  if(!confirm(`목록에서 '${it.minor}' 항목을 삭제할까요? (이미 찍은 사진은 유지됩니다)`))return;
  saveList(l.filter(i=>itemKey(i)!==colSel));colSel=null;setSetting("colSel","");renderColList();
};
$("colBlurChk").onchange=()=>setSetting("colBlur",$("colBlurChk").checked);
$("collectOpen").onclick=colStart;
$("colShot").onclick=colShoot;
$("colClose").onclick=()=>{colStop();col.close();};
col.addEventListener("close",colStop);
$("colUndo").onclick=async()=>{if(colLast==null||!confirm("마지막으로 찍은 사진을 삭제할까요?"))return;await dbTx("readwrite",st=>st.delete(colLast));await colRefresh();refreshDatasetInfo();};
$("dsLoadBtn").onclick=async()=>{
  if(busy)return;
  const rows=(await dbAll()).filter(r=>r.unlabeled);
  if(!rows.length){alert("불러올 미라벨 촬영 사진이 없습니다.");return;}
  const known=new Set(files.map(fileKey));let add=0;
  for(const r of rows){if(files.length>=MAX_FILES)break;const f=new File([r.blob],r.fileName,{type:"image/jpeg",lastModified:new Date(r.createdAt).getTime()});if(known.has(fileKey(f)))continue;files.push(f);presetCls.set(f.name,{major:r.major||"",minor:r.minor||"",equip:r.equip||""});add++;}
  renderPreviews();notice(`촬영 사진 ${add}장을 분석 목록에 불러왔습니다. 촬영 때 고른 분류가 결과 카드에 미리 입력됩니다. 분석 후 박스·이름을 확인하고 '학습데이터에 담기'를 누르세요.`);
  scrollTo({top:0,behavior:"smooth"});
};

/* ---------- 저장된 사진 목록 (전체 보기 · 항목별 필터 · 크게 보기 · 삭제) ---------- */
const gal=$("galDialog");let galUrls=[],galTok=0;
function galRevoke(){galUrls.forEach(u=>URL.revokeObjectURL(u));galUrls=[];}
async function galRender(){
  const rows=(await dbAll()).sort((a,b)=>b.id-a.id);
  const keys=new Map();rows.forEach(r=>{const k=itemKey({major:r.major,minor:r.minor||"(분류 없음)",equip:r.equip});keys.set(k,(keys.get(k)||0)+1);});
  const sel=$("galFilter"),cur=sel.value||"";
  sel.innerHTML=`<option value="">전체 (${rows.length}장)</option>`+[...keys].map(([k,n])=>{const [mj,mn,eq]=k.split("|");return `<option value="${escapeHtml(k)}">${escapeHtml((mj?mj+" · ":"")+mn+(eq?" ("+eq+")":""))} — ${n}장</option>`;}).join("");
  sel.value=keys.has(cur)?cur:"";
  const f=sel.value,show=f?rows.filter(r=>itemKey({major:r.major,minor:r.minor||"(분류 없음)",equip:r.equip})===f):rows;
  const tok=++galTok;galRevoke();const grid=$("galGrid");grid.innerHTML="";
  $("galCount").textContent=`${show.length}장`;
  if(!show.length){grid.innerHTML='<p class="muted">저장된 사진이 없습니다.</p>';grid.style.display="block";return;}
  grid.style.display="";
  const pending=[];
  for(const r of show){
    const cell=document.createElement("div");cell.className="galCell";
    const img=document.createElement("img");img.loading="lazy";img.decoding="async";img.alt=r.fileName||"";
    if(r.thumb){const u=URL.createObjectURL(r.thumb);galUrls.push(u);img.src=u;}else pending.push([r,img]);
    img.onclick=()=>{const bu=URL.createObjectURL(r.blob);$("bigImg").src=bu;const d=$("bigDialog");d.onclose=()=>URL.revokeObjectURL(bu);d.showModal();};
    const bd=document.createElement("span");const lab=!r.unlabeled&&r.parts.length;bd.className="bd"+(lab?" ok":"");bd.textContent=(r.minor||"분류 없음")+" · "+(lab?`박스 ${r.parts.length}`:"미라벨");
    const x=document.createElement("button");x.type="button";x.className="x";x.textContent="✕";x.setAttribute("aria-label","사진 삭제");
    x.onclick=async()=>{if(!confirm("이 사진을 삭제할까요?"))return;await dbTx("readwrite",st=>st.delete(r.id));await galRender();refreshDatasetInfo();if(col.open)colRefresh();};
    cell.append(img,bd,x);grid.append(cell);
  }
  // 썸네일이 없는 예전 사진은 하나씩 만들어 저장 (다음부터는 즉시 표시)
  for(const [r,img] of pending){
    if(tok!==galTok)return;
    try{const t=await makeThumb(r.blob);if(tok!==galTok)return;r.thumb=t;await dbPut(r);const u=URL.createObjectURL(t);galUrls.push(u);img.src=u;}catch{}
  }
}
async function galOpen(filterKey){gal.showModal();$("galFilter").value=filterKey||"";await galRender();}
$("galFilter").onchange=galRender;
$("galClose").onclick=()=>gal.close();
gal.addEventListener("close",galRevoke);
$("colGalBtn").onclick=()=>galOpen(colSel||"");
$("colThumb").onclick=()=>galOpen(colSel||"");
$("dsGalBtn").onclick=()=>galOpen("");

/* ---------- 백업 · 복원 · 영구 저장 (데이터 보호) ---------- */
const bytesMB=n=>(n/1048576).toFixed(n>=104857600?0:1);
async function refreshStorageInfo(){
  const el=$("bkInfo");if(!el)return;
  try{
    const persisted=navigator.storage?.persisted?await navigator.storage.persisted():false;
    const est=navigator.storage?.estimate?await navigator.storage.estimate():null;
    const rows=await dbAll();const mine=rows.reduce((n,r)=>n+(r.blob?r.blob.size:0)+(r.thumb?r.thumb.size:0),0);
    el.textContent=`사진 데이터 약 ${bytesMB(mine)}MB`+(est&&est.quota?` · 기기 여유 공간 약 ${bytesMB(est.quota-est.usage)}MB`:"")+` · 영구 저장 ${persisted?"✅ 허용됨 (브라우저가 임의로 지우지 않음)":"⚠️ 미허용 (저장 공간이 부족하면 지워질 수 있음)"}`;
    $("bkPersistBtn").hidden=persisted||!navigator.storage?.persist;
  }catch{el.textContent="저장 상태를 확인할 수 없습니다.";}
}
async function requestPersist(){try{if(navigator.storage?.persist&&!(await navigator.storage.persisted()))await navigator.storage.persist();}catch{}refreshStorageInfo();}
function downloadBlob(blob,name){const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),4000);}
async function exportBackup(){
  const rows=(await dbAll()).sort((a,b)=>a.id-b.id),list=getList();
  if(!rows.length&&!list.length){alert("백업할 데이터가 없습니다.");return;}
  const total=rows.reduce((n,r)=>n+(r.blob?r.blob.size:0),0);
  if(!confirm(`사진 ${rows.length}장(약 ${bytesMB(total)}MB)과 설비 목록 ${list.length}개를 백업 파일로 내보냅니다.${total>600*1048576?"\n\n⚠️ 용량이 커서 폰 메모리가 부족할 수 있습니다. 실패하면 사진이 적을 때 자주 백업해 주세요.":""}\n계속할까요?`))return;
  const enc=new TextEncoder(),files=[],recs=[];
  try{
    for(let i=0;i<rows.length;i++){const r=rows[i],pn=`photos/${String(i+1).padStart(5,"0")}.jpg`;
      files.push({name:"backup/"+pn,data:new Uint8Array(await r.blob.arrayBuffer())});
      recs.push({photo:pn,major:r.major||"",minor:r.minor||"",equip:r.equip||"",fileName:r.fileName||"",createdAt:r.createdAt||"",unlabeled:!!r.unlabeled,parts:r.parts||[]});}
    files.push({name:"backup/records.json",data:enc.encode(JSON.stringify(recs))});
    files.push({name:"backup/list.json",data:enc.encode(JSON.stringify(list))});
    files.push({name:"backup/README.txt",data:enc.encode("설비 사진 분석기 전체 백업 파일입니다. 앱의 '백업 불러오기'로 복원하세요.\n")});
    const d=new Date(),p=n=>String(n).padStart(2,"0");
    downloadBlob(makeZip(files),`backup_${d.getFullYear()}${p(d.getMonth()+1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}.zip`);
  }catch(e){alert("백업 실패(메모리 부족일 수 있음): "+(e.message||e));}
}
function readZip(buf){
  const dv=new DataView(buf),u8=new Uint8Array(buf),td=new TextDecoder();let e=-1;
  for(let i=buf.byteLength-22;i>=Math.max(0,buf.byteLength-65557);i--){if(dv.getUint32(i,true)===0x06054b50){e=i;break;}}
  if(e<0)throw new Error("ZIP 파일이 아닙니다.");
  const n=dv.getUint16(e+10,true);let p=dv.getUint32(e+16,true);const out=new Map();
  for(let k=0;k<n;k++){
    if(dv.getUint32(p,true)!==0x02014b50)throw new Error("ZIP 파일이 손상되었습니다.");
    const method=dv.getUint16(p+10,true),csz=dv.getUint32(p+20,true),nl=dv.getUint16(p+28,true),xl=dv.getUint16(p+30,true),cl=dv.getUint16(p+32,true),off=dv.getUint32(p+42,true);
    const name=td.decode(u8.subarray(p+46,p+46+nl));
    if(method!==0)throw new Error("압축된 ZIP은 지원하지 않습니다. 이 앱에서 만든 백업 파일만 불러올 수 있습니다.");
    const st=off+30+dv.getUint16(off+26,true)+dv.getUint16(off+28,true);
    out.set(name,u8.subarray(st,st+csz));p+=46+nl+xl+cl;
  }
  return out;
}
async function importBackup(file){
  try{
    const z=readZip(await file.arrayBuffer()),td=new TextDecoder();
    const rj=z.get("backup/records.json");if(!rj)throw new Error("이 앱의 백업 파일이 아닙니다.");
    const recs=JSON.parse(td.decode(rj)),lj=z.get("backup/list.json"),list=lj?JSON.parse(td.decode(lj)):[];
    const have=new Set((await dbAll()).map(r=>(r.fileName||"")+"|"+(r.createdAt||"")));
    let add=0,dup=0,li=0;
    for(const r of recs){
      const key=(r.fileName||"")+"|"+(r.createdAt||"");if(have.has(key)){dup++;continue;}
      const ph=z.get("backup/"+r.photo);if(!ph)continue;
      await dbPut({blob:new Blob([ph],{type:"image/jpeg"}),parts:r.parts||[],major:r.major||"",minor:r.minor||"",equip:r.equip||"",unlabeled:!!r.unlabeled,fileName:r.fileName,createdAt:r.createdAt});
      have.add(key);add++;
    }
    for(const it of list)if(it&&it.minor&&colAddItem({major:it.major||"",minor:it.minor,equip:it.equip||""}))li++;
    alert(`복원 완료: 사진 ${add}장 추가, 이미 있던 사진 ${dup}장 건너뜀, 목록 ${li}개 추가`);
    refreshDatasetInfo();refreshStorageInfo();if(col.open)colRefresh();
  }catch(e){alert("불러오기 실패: "+(e.message||e));}
}
$("bkExportBtn").onclick=exportBackup;
$("bkImportBtn").onclick=()=>$("bkFile").click();
$("bkFile").onchange=e=>{const f=e.target.files[0];e.target.value="";if(f)importBackup(f);};
$("bkPersistBtn").onclick=async()=>{await requestPersist();const ok=navigator.storage?.persisted&&await navigator.storage.persisted();if(!ok)alert("브라우저가 영구 저장을 허용하지 않았습니다. 홈 화면에 앱을 설치하면 허용될 가능성이 높아집니다. 그동안은 백업을 자주 내보내 주세요.");};
requestPersist();

/* ---------- 새 버전 확인 (사진 데이터는 건드리지 않고 앱 캐시만 갱신) ---------- */
$("updBtn").onclick=async()=>{
  const b=$("updBtn");b.disabled=true;b.textContent="확인 중…";
  try{
    const r=await fetch("./version.json?t="+Date.now(),{cache:"no-store"});const v=await r.json();
    if(String(v.build)===String(BUILD)){alert(`이미 최신 버전입니다. (BUILD ${BUILD})`);}
    else{
      if(!confirm(`새 버전(BUILD ${v.build})이 있습니다. 지금 갱신할까요?\n(저장된 사진과 목록은 지워지지 않습니다)`)){return;}
      try{const regs=await navigator.serviceWorker.getRegistrations();for(const g of regs)await g.unregister();}catch{}
      try{const ks=await caches.keys();for(const k of ks)if(k.startsWith("sfea-"))await caches.delete(k);}catch{}
      location.reload();return;
    }
  }catch(e){alert("서버에서 버전 정보를 가져오지 못했습니다. 인터넷 연결을 확인해 주세요.\n(서버가 아직 이전 버전이면 GitHub의 Actions 탭에서 배포가 끝났는지 확인하세요.)");}
  finally{b.disabled=false;b.textContent="🔄 새 버전 확인";}
};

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
