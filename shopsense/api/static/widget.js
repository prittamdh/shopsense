/* ShopSense search widget. One tag on any storefront:
 *   <script src="https://YOUR-HOST/widget.js" data-store="ptron" defer></script>
 * Options (data-*): store (required), hijack="CSS selector of the store's search input" to open
 * the AI search from it, button="false" to hide the floating button, accent="#hex".
 * Everything renders inside a shadow root, so the store's CSS can't break it (or vice versa). */
(function () {
  var me = document.currentScript || document.querySelector("script[data-store]");
  if (!me) return;
  var API = new URL(me.src, location.href).origin, STORE = me.dataset.store, ACCENT = me.dataset.accent || "#2f5bd3";
  var host = document.createElement("div"); host.id = "shopsense-widget";
  document.body.appendChild(host);
  var root = host.attachShadow({mode: "open"});
  root.innerHTML = '<style>' +
    ':host{all:initial}*{box-sizing:border-box;font-family:system-ui,-apple-system,Segoe UI,sans-serif}' +
    '.fab{position:fixed;right:20px;bottom:20px;z-index:2147483000;background:' + ACCENT + ';color:#fff;border:0;border-radius:28px;padding:12px 18px;font-size:15px;box-shadow:0 6px 20px rgba(0,0,0,.2);cursor:pointer}' +
    '.ov{position:fixed;inset:0;z-index:2147483001;background:rgba(20,20,20,.45);display:none;align-items:flex-start;justify-content:center;padding:6vh 12px}' +
    '.ov.open{display:flex}.box{background:#fff;color:#1c1c1a;width:min(760px,100%);max-height:86vh;border-radius:16px;overflow:hidden;display:flex;flex-direction:column}' +
    '.top{display:flex;gap:8px;padding:14px;border-bottom:1px solid #eee}input{flex:1;font-size:17px;padding:10px 12px;border:1px solid #ddd;border-radius:10px;outline-color:' + ACCENT + '}' +
    '.x{border:0;background:#f2f2f2;border-radius:10px;padding:0 14px;font-size:18px;cursor:pointer}' +
    '.ex{display:flex;gap:6px;flex-wrap:wrap;padding:10px 14px 0}.ex button{border:0;background:#eef1fb;border-radius:14px;padding:5px 10px;font-size:13px;cursor:pointer}' +
    '.meta{padding:8px 14px 0;color:#777;font-size:12px}.list{overflow:auto;padding:8px 14px 14px;display:grid;gap:8px}' +
    'a.r{display:flex;gap:12px;padding:8px;border-radius:10px;text-decoration:none;color:inherit;border:1px solid #f0f0f0}a.r:hover{border-color:' + ACCENT + '}' +
    'a.r img{width:72px;height:72px;object-fit:contain;flex:none;background:#fafafa;border-radius:8px}.t{font-weight:600;font-size:14px;line-height:1.35;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}' +
    '.p{font-weight:700;margin-top:2px}.off{color:#1d7a46;font-weight:500;font-size:12px;margin-left:6px}.c{display:flex;flex-wrap:wrap;gap:4px;margin-top:4px}' +
    '.c span{background:#f3f3f1;border-radius:6px;padding:1px 6px;font-size:11px}.oos{color:#b3261e;font-size:12px}.by{padding:6px 14px 10px;color:#aaa;font-size:11px;text-align:right}' +
    '</style>' +
    (me.dataset.button === "false" ? '' : '<button class="fab" part="button">🔍 Search smarter</button>') +
    '<div class="ov"><div class="box"><div class="top"><input placeholder="Try: gym ke liye earbuds 1500 tak" aria-label="Search products">' +
    '<button class="x" aria-label="Close">×</button></div><div class="ex"></div><div class="meta"></div><div class="list"></div>' +
    '<div class="by">AI search by ShopSense</div></div></div>';
  var ov = root.querySelector(".ov"), input = root.querySelector("input"), list = root.querySelector(".list"),
      meta = root.querySelector(".meta"), ex = root.querySelector(".ex");
  ["earbuds for gym under 2000", "calling smartwatch 3000 tak", "long battery neckband", "waterproof speaker"].forEach(function (q) {
    var b = document.createElement("button"); b.textContent = q; b.onclick = function () { input.value = q; run(); }; ex.appendChild(b);
  });
  function open(q) { ov.classList.add("open"); if (q) { input.value = q; run(); } setTimeout(function () { input.focus(); }, 0); }
  function close() { ov.classList.remove("open"); }
  var fab = root.querySelector(".fab"); if (fab) fab.onclick = function () { open(); };
  root.querySelector(".x").onclick = close;
  ov.addEventListener("click", function (e) { if (e.target === ov) close(); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") close(); });
  var esc = function (s) { return String(s).replace(/[&<>"']/g, function (c) { return "&#" + c.charCodeAt(0) + ";"; }); };
  var inr = function (n) { return "₹" + Math.round(n).toLocaleString("en-IN"); };
  function chips(p) {
    var c = [];
    if (p.battery_hours_total) c.push(p.battery_hours_total + "h battery"); if (p.battery_days) c.push(p.battery_days + " days");
    if (p.anc) c.push("ANC"); if (p.bt_calling) c.push("BT calling"); if (p.ip_rating) c.push(p.ip_rating);
    if (p.output_watts) c.push(p.output_watts + "W"); if (p.capacity_mah) c.push(p.capacity_mah + "mAh"); if (p.display_inch) c.push(p.display_inch + '"');
    return c.slice(0, 4).map(function (x) { return "<span>" + esc(x) + "</span>"; }).join("");
  }
  var timer, seq = 0;
  function run() {
    var q = input.value.trim(); if (q.length < 2) { list.innerHTML = ""; meta.textContent = ""; return; }
    var mine = ++seq;
    fetch(API + "/v1/" + encodeURIComponent(STORE) + "/search?q=" + encodeURIComponent(q) + "&k=8")
      .then(function (r) { return r.json(); }).then(function (d) {
        if (mine !== seq) return;
        meta.textContent = (d.results || []).length + " results" + (d.max_price ? " under " + inr(d.max_price) : "") + " · " + d.ms + " ms";
        list.innerHTML = (d.results || []).map(function (p) {
          return '<a class="r" href="' + esc(p.url) + '">' + (p.image ? '<img loading="lazy" src="' + esc(p.image) + '" alt="">' : "") +
            '<div><div class="t">' + esc(p.title) + '</div><div class="p">' + inr(p.price) +
            (p.discount_pct ? '<span class="off">' + Math.round(p.discount_pct) + "% off</span>" : "") + "</div>" +
            '<div class="c">' + chips(p) + "</div>" + (p.in_stock === false ? '<div class="oos">Out of stock</div>' : "") + "</div></a>";
        }).join("") || "<div class='meta'>No matches. Try fewer words.</div>";
      }).catch(function () { if (mine === seq) meta.textContent = "Search is waking up, try again in a moment."; });
  }
  input.addEventListener("input", function () { clearTimeout(timer); timer = setTimeout(run, 300); });
  input.addEventListener("keydown", function (e) { if (e.key === "Enter") { clearTimeout(timer); run(); } });
  if (me.dataset.hijack) {
    document.addEventListener("focusin", function (e) {
      if (e.target.matches && e.target.matches(me.dataset.hijack)) { var v = e.target.value; e.target.blur(); open(v); }
    });
  }
  window.ShopSense = {open: open, close: close};
})();
