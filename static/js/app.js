// ── Global CSRF fetch interceptor (Same-origin only) ─────────────────────────
const _originalFetch = window.fetch;
window.fetch = function(url, options = {}) {
  options = options || {};
  const method = (options.method || 'GET').toUpperCase();
  if (!['GET', 'HEAD', 'OPTIONS', 'TRACE'].includes(method)) {
    // Check if destination is same-origin
    let isSameOrigin = false;
    try {
      // Resolve relative or absolute URL against window.location.origin
      const reqUrl = new URL(typeof url === 'string' ? url : (url && url.url ? url.url : url), window.location.origin);
      isSameOrigin = (reqUrl.origin === window.location.origin);
    } catch (_) {
      isSameOrigin = false;
    }

    if (isSameOrigin) {
      options.headers = options.headers || {};
      const csrfMeta = document.querySelector('meta[name="csrf-token"]');
      const token = csrfMeta ? csrfMeta.getAttribute('content') : '';
      if (token) {
        if (options.headers instanceof Headers) {
          if (!options.headers.has('X-CSRFToken')) {
            options.headers.append('X-CSRFToken', token);
          }
        } else if (Array.isArray(options.headers)) {
          if (!options.headers.some(([k]) => k.toLowerCase() === 'x-csrftoken')) {
            options.headers.push(['X-CSRFToken', token]);
          }
        } else {
          if (!Object.keys(options.headers).some(k => k.toLowerCase() === 'x-csrftoken')) {
            options.headers['X-CSRFToken'] = token;
          }
        }
      }
    }
  }
  return _originalFetch.call(this, url, options);
};

// ── Mobile sidebar toggle ─────────────────────────────────────────────────────
const sidebar = document.getElementById('sidebar');
document.addEventListener('click', e => {
  if (!sidebar) return;
  const isToggle = e.target.closest('.sidebar-toggle');
  const inSidebar = e.target.closest('.sidebar');
  if (!isToggle && !inSidebar && sidebar.classList.contains('open')) {
    sidebar.classList.remove('open');
  }
});

// ── Auto-dismiss toasts ────────────────────────────────────────────────────────
document.querySelectorAll('.toast').forEach(t => {
  setTimeout(() => t.remove(), 3500);
});

// ── Number formatter (reusable in templates) ──────────────────────────────────
function formatINR(n) {
  if (n == null || isNaN(n)) return '₹0';
  n = +n;
  if (n < 1e5)  return '₹' + n.toLocaleString('en-IN', {maximumFractionDigits:0});
  if (n < 1e7)  return '₹' + (n / 1e5).toFixed(2) + 'L';
  return '₹' + (n / 1e7).toFixed(2) + 'Cr';
}

// ── KPI live poll (dashboard refreshes metrics every 60s) ─────────────────────
if (document.getElementById('kpi-survival')) {
  setInterval(async () => {
    try {
      const res  = await fetch('/api/metrics');
      const data = await res.json();

      const set = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
      set('kpi-survival',  data.survival_months === 999 ? '∞' : data.survival_months);
      set('kpi-liquidity', data.liquidity_score);
      set('kpi-rigidity',  data.rigidity_score);
      set('kpi-expense',   data.avg_monthly_expense_fmt);
    } catch (_) { /* silent */ }
  }, 60_000);
}