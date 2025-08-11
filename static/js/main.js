// Typewriter effect for hero title
(function () {
  const el = document.getElementById('hero-title');
  if (!el) return;
  const full = el.textContent || '';
  el.textContent = '';
  let i = 0;
  const typer = () => {
    if (i <= full.length) {
      el.textContent = full.slice(0, i);
      i++;
      setTimeout(typer, 60);
    } else {
      // gentle glow after typing
      el.style.textShadow = '0 0 24px rgba(255,255,255,0.25)';
    }
  };
  setTimeout(typer, 400);
})();

// Scroll reveal for elements with .reveal
(function () {
  const items = Array.from(document.querySelectorAll('.reveal'));
  if (!items.length) return;
  const onScroll = () => {
    const h = window.innerHeight;
    for (const it of items) {
      const rect = it.getBoundingClientRect();
      if (rect.top < h - 80) it.classList.add('active');
    }
  };
  window.addEventListener('scroll', onScroll);
  onScroll();
})();

