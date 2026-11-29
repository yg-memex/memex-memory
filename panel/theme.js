/* panel/theme.js：localStorage 记忆 + data-theme 切换 + 事件广播（右上角图标） */
(function(){
  var KEY = "memex-theme";
  function current(){ try { return localStorage.getItem(KEY) || "dark"; } catch(e){ return "dark"; } }
  function icon(t){
    // 显示“当前主题”的图标：深色给月亮，浅色给太阳
    return t === "light"
      ? '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><circle cx="12" cy="12" r="4.2" fill="none" stroke="currentColor" stroke-width="1.6"/><g stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M12 3.2v2.1M12 18.7v2.1M3.2 12h2.1M18.7 12h2.1M5.8 5.8l1.5 1.5M16.7 16.7l1.5 1.5M18.2 5.8l-1.5 1.5M7.3 16.7l-1.5 1.5"/></g></svg>'
      : '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path d="M20.2 14.6A8.2 8.2 0 0 1 9.4 3.8a8.4 8.4 0 1 0 10.8 10.8Z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/></svg>';
  }
  function place(b){
    var main = document.querySelector("body > header") || document.querySelector("header");
    var host = (main && (main.querySelector(".navlinks") || main.querySelector(".chips")
            || main.querySelector(".bar") || main.querySelector("nav")))
            || main
            || document.querySelector(".navlinks")
            || document.querySelector(".nav");
    if (host) {
      b.classList.add(host.classList.contains("bar") ? "in-bar" : "in-nav");
      var nav = host.tagName === "HEADER" ? host.querySelector("a.nav") : null;
      if (nav) { b.classList.add("in-head"); host.insertBefore(b, nav); }
      else host.appendChild(b);
    } else { b.classList.add("fixed"); document.body.appendChild(b); }
  }
  function apply(t){
    if (t === "light") document.documentElement.setAttribute("data-theme","light");
    else document.documentElement.removeAttribute("data-theme");
    var b = document.getElementById("themeBtn");
    if (b){
      b.innerHTML = icon(t);
      b.title = t === "light" ? "当前浅色，点一下变深色" : "当前深色，点一下变浅色";
      b.setAttribute("aria-label", b.title);
      b.setAttribute("aria-pressed", t === "light" ? "true":"false");
    }
    window.dispatchEvent(new CustomEvent("memex-theme",{detail:t}));
  }
  function toggle(){ var t = current() === "light" ? "dark" : "light"; try{ localStorage.setItem(KEY,t); }catch(e){} apply(t); }
  var m = /[?&]theme=(light|dark)/.exec(location.search);
  if (m){ try{ localStorage.setItem(KEY,m[1]); }catch(e){} }
  apply(current());
  window.addEventListener("DOMContentLoaded", function(){
    if (!document.getElementById("themeBtn")){
      var b = document.createElement("button");
      b.id = "themeBtn"; b.type = "button"; b.onclick = toggle;
      place(b);
    }
    apply(current());
  });
  window.memexTheme = current;
})();
