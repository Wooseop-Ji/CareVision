(function () {
  if (window.__cvNavReady) return;
  window.__cvNavReady = true;

  var LINKS = [
    {
      href: "/",
      match: ["/", "/monitor"],
      ico: "◎",
      lab: "모니터",
      desc: "낙상 실시간 영상 · 관제",
    },
    {
      href: "/guardian",
      match: ["/guardian"],
      ico: "☎",
      lab: "보호자",
      desc: "알림 · AI 어시스턴트",
    },
    {
      href: "/medication",
      match: ["/medication"],
      ico: "💊",
      lab: "복약",
      desc: "복약 확인 · 스케줄",
    },
    {
      href: "/overview",
      match: ["/overview"],
      ico: "▦",
      lab: "개요",
      desc: "CareVision 기능 한눈에",
    },
  ];

  function path() {
    var p = (location.pathname || "/").replace(/\/+$/, "");
    return p || "/";
  }

  function isActive(item) {
    var cur = path();
    return (item.match || [item.href]).some(function (m) {
      var mm = String(m).replace(/\/+$/, "") || "/";
      return mm === cur;
    });
  }

  function ensureCss() {
    if (document.getElementById("cv-nav-css")) return;
    var link = document.createElement("link");
    link.id = "cv-nav-css";
    link.rel = "stylesheet";
    link.href = "/static/nav.css";
    document.head.appendChild(link);
  }

  function build() {
    ensureCss();
    document.body.classList.add("cv-has-nav");

    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "cv-nav-btn";
    btn.setAttribute("aria-label", "메뉴 열기");
    btn.innerHTML = "<span></span><span></span><span></span>";

    var backdrop = document.createElement("div");
    backdrop.className = "cv-nav-backdrop";

    var drawer = document.createElement("aside");
    drawer.className = "cv-nav-drawer";
    drawer.setAttribute("aria-label", "사이트 메뉴");

    var listHtml = LINKS.map(function (item) {
      var cls = isActive(item) ? "active" : "";
      return (
        '<a class="' +
        cls +
        '" href="' +
        item.href +
        '">' +
        '<span class="ico">' +
        item.ico +
        "</span>" +
        "<span><div class=\"lab\">" +
        item.lab +
        '</div><div class="desc">' +
        item.desc +
        "</div></span></a>"
      );
    }).join("");

    drawer.innerHTML =
      '<div class="cv-nav-head">' +
      '<div class="cv-nav-mark">CV</div>' +
      "<div><div class=\"cv-nav-title\">CareVision</div>" +
      '<div class="cv-nav-sub">페이지 이동</div></div>' +
      '<button type="button" class="cv-nav-close" aria-label="닫기">×</button>' +
      "</div>" +
      '<nav class="cv-nav-list">' +
      listHtml +
      "</nav>" +
      '<div class="cv-nav-foot">낙상 · 복약 · 보호자 알림을 한 서버에서 연결합니다.</div>';

    function open() {
      btn.classList.add("open");
      backdrop.classList.add("show");
      drawer.classList.add("open");
      btn.setAttribute("aria-label", "메뉴 닫기");
    }
    function close() {
      btn.classList.remove("open");
      backdrop.classList.remove("show");
      drawer.classList.remove("open");
      btn.setAttribute("aria-label", "메뉴 열기");
    }
    function toggle() {
      if (drawer.classList.contains("open")) close();
      else open();
    }

    btn.addEventListener("click", toggle);
    backdrop.addEventListener("click", close);
    drawer.querySelector(".cv-nav-close").addEventListener("click", close);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") close();
    });

    document.body.appendChild(backdrop);
    document.body.appendChild(drawer);
    document.body.appendChild(btn);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", build);
  } else {
    build();
  }
})();
