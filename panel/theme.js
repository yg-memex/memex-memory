/* panel/theme.js：localStorage 记忆 + data-theme 切换 + 事件广播 */
(function(){
  var KEY = "memex-theme";
  function current(){ try { return localStorage.getItem(KEY) || "dark"; } catch(e){ return "dark"; } }
  function apply(t){
    if (t === "light") document.documentElement.setAttribute("data-theme","light");
    else document.documentElement.removeAttribute("data-theme");
    var b = document.getElementById("themeBtn");
    if (b){ b.textContent = t === "light" ? "深色" : "浅色"; b.setAttribute("aria-pressed", t === "light" ? "true":"false"); }
    window.dispatchEvent(new CustomEvent("memex-theme",{detail:t}));
  }
  function toggle(){ var t = current() === "light" ? "dark" : "light"; try{ localStorage.setItem(KEY,t); }catch(e){} apply(t); }
  var m = /[?&]theme=(light|dark)/.exec(location.search);
  if (m){ try{ localStorage.setItem(KEY,m[1]); }catch(e){} }
  apply(current());
  window.addEventListener("DOMContentLoaded", function(){
    if (!document.getElementById("themeBtn")){
      var b = document.createElement("button");
      b.id="themeBtn"; b.type="button"; b.title="切换深色/浅色"; b.onclick=toggle;
      document.body.appendChild(b);
    }
    apply(current());
  });
  window.memexTheme = current;
})();
