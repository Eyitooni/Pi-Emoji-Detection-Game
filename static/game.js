
let selectedMode = "game";
let currentState = null;
let captureRequested = false;
let advanceTimer = null;
const $ = id => document.getElementById(id);
document.querySelectorAll(".mode-card").forEach(btn => btn.addEventListener("click", () => {
  document.querySelectorAll(".mode-card").forEach(b => b.classList.remove("selected"));
  btn.classList.add("selected"); selectedMode = btn.dataset.mode;
}));
async function post(url, body={}) {
  const res = await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  return res.json();
}
function show(id){["setup","arena","results"].forEach(x=>$(x).classList.toggle("hidden",x!==id));}
async function begin(mode, p1, p2) {
  if (advanceTimer) clearTimeout(advanceTimer);
  captureRequested = false;
  await post("/api/start",{mode,player1:p1,player2:p2});
  show("arena"); refresh();
}
$("start").onclick = () => begin(selectedMode,$("p1").value.trim()||"Player 1",$("p2").value.trim()||"Player 2");
$("again").onclick = () => begin("game",currentState.players[0],currentState.players[1]);
$("menu").onclick = async () => {if(advanceTimer)clearTimeout(advanceTimer);await post("/api/reset");show("setup");};
async function progressRound(){
  if (advanceTimer) clearTimeout(advanceTimer);
  const result=await post("/api/next");
  captureRequested=false;
  if(result.finished){await refresh();show("results");}
  else refresh();
}
function scheduleAutoAdvance(){
  if(advanceTimer)clearTimeout(advanceTimer);
  advanceTimer=setTimeout(async()=>{
    if(currentState && currentState.mode==="practice"){
      await post("/api/practice-next");captureRequested=false;refresh();
    }else progressRound();
  },2500);
}
async function refresh(){
  try{
    const s=await (await fetch("/api/state")).json(); currentState=s;
    $("camera-status").textContent=s.camera.toUpperCase();
    $("status").textContent=s.status;
    $("face-hint").textContent=s.faces>=2?"Both player zones detected ✓":`${s.faces}/2 faces detected — P1 left, P2 right`;
    $("name1").textContent=s.players[0].toUpperCase(); $("name2").textContent=s.players[1].toUpperCase();
    $("score-name1").textContent=s.players[0].toUpperCase(); $("score-name2").textContent=s.players[1].toUpperCase();
    $("live1").textContent=(s.round_scores[0]||0)+"%"; $("live2").textContent=(s.round_scores[1]||0)+"%";
    $("bar1").style.width=(s.round_scores[0]||0)+"%"; $("bar2").style.width=(s.round_scores[1]||0)+"%";
    $("score1").textContent=s.scores[0]; $("score2").textContent=s.scores[1];
    if(s.target){$("target-emoji").textContent=s.target.emoji;$("target-name").textContent=s.target.name;}
    $("arena-title").innerHTML=s.mode==="practice"?"PRACTICE <span>• NO POINTS</span>":`ROUND ${s.round} <span>/ ${s.total_rounds}</span>`;
    const countdown=$("countdown");
    if(s.phase==="countdown"){
      countdown.classList.remove("hidden");
      $("countdown-number").textContent=Math.max(1,Math.ceil(s.remaining));
      $("round-phase-title").textContent="AUTOMATIC EXPRESSION CAPTURE";
      $("round-phase-help").textContent="Match the emoji before the countdown ends.";
      $("auto-pill").textContent="AUTO CAPTURE ON";
      if(s.remaining<=0 && !captureRequested){
        captureRequested=true;
        await post("/api/capture");
        await refresh();
        scheduleAutoAdvance();
      }
    }else if(s.phase==="captured"){
      countdown.classList.remove("hidden");
      $("countdown-number").textContent="✓";
      $("round-phase-title").textContent="EXPRESSION CAPTURED";
      $("round-phase-help").textContent=`Best matches: ${s.captured[0]}% and ${s.captured[1]}% · next round starting`;
      $("auto-pill").textContent="ROUND SAVED";
      if(!advanceTimer && !captureRequested){captureRequested=true;scheduleAutoAdvance();}
    }else countdown.classList.add("hidden");

    if(s.mode==="finished"){
      const w=s.winner;
      $("winner-title").textContent=w===-1?"IT'S A TIE!":`${s.players[w].toUpperCase()} WINS!`;
      $("winner-sub").textContent=w===-1?"An evenly matched face-off!":"The expression champion has been crowned.";
      $("final-name1").textContent=s.players[0];$("final-name2").textContent=s.players[1];
      $("final-score1").textContent=s.scores[0];$("final-score2").textContent=s.scores[1];
      show("results");
    }
  }catch(e){$("status").textContent="Reconnecting…";}
}
setInterval(()=>{if($("setup").classList.contains("hidden") && $("results").classList.contains("hidden"))refresh();},250);
