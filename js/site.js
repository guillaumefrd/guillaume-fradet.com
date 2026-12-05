(function() {
  "use strict";

  var root = document.documentElement;
  var nav = document.getElementById('mainNav');

  // ---------- Mobile menu ----------
  var navToggle = nav && nav.querySelector('.nav-toggle');
  function setMenu(open) {
    nav.classList.toggle('open', open);
    navToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
  }
  if (navToggle) {
    navToggle.addEventListener('click', function() {
      setMenu(!nav.classList.contains('open'));
    });
    nav.querySelectorAll('.nav-link').forEach(function(link) {
      link.addEventListener('click', function() { setMenu(false); });
    });
  }

  // ---------- Highlight the current section in the navbar (homepage) ----------
  var spyLinks = nav ? Array.prototype.filter.call(nav.querySelectorAll('.nav-link'), function(link) {
    var href = link.getAttribute('href');
    return href.charAt(0) === '#' && document.getElementById(href.slice(1));
  }) : [];
  if (spyLinks.length) {
    var updateSpy = function() {
      var current = null;
      spyLinks.forEach(function(link) {
        var section = document.getElementById(link.getAttribute('href').slice(1));
        if (section.getBoundingClientRect().top <= 100) current = link;
      });
      spyLinks.forEach(function(link) { link.classList.toggle('active', link === current); });
    };
    var ticking = false;
    window.addEventListener('scroll', function() {
      if (ticking) return;
      ticking = true;
      window.requestAnimationFrame(function() { updateSpy(); ticking = false; });
    }, { passive: true });
    updateSpy();
  }

  // ---------- Experience durations ----------
  // Append a LinkedIn-style duration ("1 year 6 months") to experience dates.
  // Months are counted inclusively; a missing data-end means "until today".
  function formatDuration(months) {
    var years = Math.floor(months / 12);
    var rest = months % 12;
    var parts = [];
    if (years) parts.push(years + (years > 1 ? ' years' : ' year'));
    if (rest) parts.push(rest + (rest > 1 ? ' months' : ' month'));
    return parts.join(' ');
  }
  document.querySelectorAll('#experience h5[data-start]').forEach(function(el) {
    var start = el.getAttribute('data-start').split('-').map(Number);
    var endAttr = el.getAttribute('data-end');
    var now = new Date();
    var end = endAttr ? endAttr.split('-').map(Number) : [now.getFullYear(), now.getMonth() + 1];
    var months = (end[0] - start[0]) * 12 + (end[1] - start[1]) + 1;
    if (months > 0) {
      var span = document.createElement('span');
      span.className = 'duration';
      span.textContent = ' · ' + formatDuration(months);
      el.appendChild(span);
    }
  });

  // ---------- Portfolio: show only the first projects by default ----------
  var VISIBLE_PROJECTS = 6;
  var projects = document.querySelectorAll('.project');
  var showMore = document.getElementById('show_more_projects');
  projects.forEach(function(project, i) {
    if (i >= VISIBLE_PROJECTS) project.classList.add('is-hidden');
  });
  if (showMore) {
    if (projects.length <= VISIBLE_PROJECTS) showMore.hidden = true;
    showMore.addEventListener('click', function() {
      projects.forEach(function(project) { project.classList.remove('is-hidden'); });
      showMore.hidden = true;
    });
  }

  // ---------- Modals (native <dialog>) ----------
  document.querySelectorAll('[data-dialog]').forEach(function(trigger) {
    trigger.addEventListener('click', function(e) {
      var dialog = document.getElementById(trigger.getAttribute('href').slice(1));
      if (dialog && dialog.showModal) {
        e.preventDefault();
        dialog.showModal();
        // Focus the dialog box rather than its first button (no focus ring on the close button)
        dialog.focus();
      }
    });
  });
  document.querySelectorAll('dialog.portfolio-modal').forEach(function(dialog) {
    dialog.querySelectorAll('[data-close]').forEach(function(btn) {
      btn.addEventListener('click', function() { dialog.close(); });
    });
    // Stop any playing video when the dialog closes (reloading the embed resets it)
    dialog.addEventListener('close', function() {
      dialog.querySelectorAll('iframe.video').forEach(function(video) {
        video.src = video.src;
      });
    });
    // Close when clicking the backdrop (outside the dialog box)
    dialog.addEventListener('click', function(e) {
      if (e.target === dialog) dialog.close();
    });
  });

  // ---------- Light / dark theme (light by default, choice remembered) ----------
  // Pages with code blocks load a light and a dark highlight.js theme
  // (link[data-hljs-theme]); only the one matching the current theme is enabled.
  function applyTheme(dark) {
    if (dark) {
      root.setAttribute('data-theme', 'dark');
    } else {
      root.removeAttribute('data-theme');
    }
    document.querySelectorAll('link[data-hljs-theme]').forEach(function(link) {
      link.disabled = link.getAttribute('data-hljs-theme') !== (dark ? 'dark' : 'light');
    });
  }
  applyTheme(root.getAttribute('data-theme') === 'dark');

  document.querySelectorAll('.theme-toggle').forEach(function(btn) {
    btn.addEventListener('click', function() {
      var dark = root.getAttribute('data-theme') !== 'dark';
      applyTheme(dark);
      try { localStorage.setItem('theme', dark ? 'dark' : 'light'); } catch (e) {}
    });
  });

  // ---------- Footer year ----------
  var year = document.getElementById('year');
  if (year) year.textContent = new Date().getFullYear();
})();
