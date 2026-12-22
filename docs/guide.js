(function () {
  const selector = ".md-content article img:not(.hero-diagram)";
  let overlay = null;

  function closeLightbox() {
    if (overlay) {
      overlay.remove();
      overlay = null;
      document.body.style.overflow = "";
    }
  }

  document.addEventListener("click", function (event) {
    const img = event.target.closest(selector);
    if (!img || img.closest("h1") || img.closest(".md-logo")) {
      return;
    }
    event.preventDefault();
    closeLightbox();
    overlay = document.createElement("div");
    overlay.className = "cs-lightbox";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-label", img.alt || "Image preview");

    const zoomImg = document.createElement("img");
    zoomImg.src = img.currentSrc || img.src;
    zoomImg.alt = img.alt || "";
    overlay.appendChild(zoomImg);

    overlay.addEventListener("click", closeLightbox);
    document.body.appendChild(overlay);
    document.body.style.overflow = "hidden";
  });

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") {
      closeLightbox();
    }
  });

  // Point the language menu at the same page in the other language; both sites share their page paths.
  function linkCurrentPage() {
    const links = Array.from(document.querySelectorAll(".md-select__link[hreflang]"));
    links.forEach(function (link) {
      link.dataset.root = link.dataset.root || link.pathname;
    });
    const root = links
      .map((link) => link.dataset.root)
      .filter((path) => location.pathname.startsWith(path))
      .sort((a, b) => b.length - a.length)[0];
    if (root) {
      links.forEach(function (link) {
        link.href = link.dataset.root + location.pathname.slice(root.length);
      });
    }
  }

  window.addEventListener("popstate", closeLightbox);
  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(closeLightbox);
    document$.subscribe(linkCurrentPage);
  }
})();
