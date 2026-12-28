/* SIMPLE — leaderboard data + rendering
 *
 * To add or update a model, edit the MODELS array below. Each entry holds the
 * raw number of successes (out of ROLLOUTS) for every task at the three
 * domain-randomization levels [L0, L1, L2]. The script computes the per-level
 * and overall success rates, sorts policies by Overall (descending), and
 * renders the ranked table. No other edits are required.
 */
(function () {
  'use strict';

  const TASKS = ['XMovePick', 'BendPick', 'Handover', 'Mobile P&P', 'Grasp', 'XMoveBendPick'];
  const ROLLOUTS = 10; // rollouts per level per task

  // name: HTML allowed (for subscripts). type: policy family chip.
  // info (optional): { model, institution, method } plain text, shown in a
  // pop-up when the row is hovered or focused.
  const MODELS = [
    {
      name: '&Psi;<sub>0</sub>', type: 'VLA',
      s: { XMovePick: [10, 10, 6], BendPick: [10, 10, 10], Handover: [7, 7, 10], 'Mobile P&P': [7, 5, 6], Grasp: [10, 10, 8], XMoveBendPick: [10, 9, 9] },
    },
    {
      name: 'GR00T N1.6', type: 'VLA',
      s: { XMovePick: [10, 10, 7], BendPick: [7, 7, 6], Handover: [1, 3, 3], 'Mobile P&P': [0, 0, 0], Grasp: [9, 9, 7], XMoveBendPick: [4, 4, 1] },
    },
    {
      name: '&pi;<sub>0.5</sub>', type: 'VLA',
      s: { XMovePick: [7, 5, 1], BendPick: [10, 10, 8], Handover: [5, 4, 5], 'Mobile P&P': [3, 3, 3], Grasp: [10, 10, 8], XMoveBendPick: [0, 0, 0] },
    },
    {
      name: 'InternVLA', type: 'VLA',
      s: { XMovePick: [0, 0, 0], BendPick: [5, 5, 0], Handover: [0, 0, 0], 'Mobile P&P': [0, 0, 0], Grasp: [0, 0, 0], XMoveBendPick: [3, 5, 7] },
    },
    {
      name: 'H-RDT', type: 'Video',
      s: { XMovePick: [0, 0, 2], BendPick: [0, 0, 1], Handover: [0, 1, 0], 'Mobile P&P': [0, 0, 0], Grasp: [0, 0, 0], XMoveBendPick: [0, 0, 0] },
    },
    {
      name: 'DreamZero', type: 'WAM',
      s: { XMovePick: [10, 10, 10], BendPick: [9, 9, 8], Handover: [7, 8, 9], 'Mobile P&P': [5, 3, 3], Grasp: [9, 10, 7], XMoveBendPick: [0, 0, 1] },
    },
    {
      name: 'EgoVLA', type: 'VLA',
      s: { XMovePick: [0, 1, 2], BendPick: [7, 5, 8], Handover: [0, 4, 3], 'Mobile P&P': [0, 0, 0], Grasp: [10, 10, 7], XMoveBendPick: [3, 5, 4] },
    },
    {
      name: 'DP', type: 'IL',
      s: { XMovePick: [3, 3, 2], BendPick: [10, 8, 6], Handover: [3, 2, 4], 'Mobile P&P': [4, 0, 0], Grasp: [8, 9, 8], XMoveBendPick: [0, 0, 0] },
    },
    {
      name: 'ACT', type: 'IL',
      s: { XMovePick: [10, 10, 5], BendPick: [10, 9, 9], Handover: [7, 7, 10], 'Mobile P&P': [5, 5, 5], Grasp: [10, 10, 8], XMoveBendPick: [9, 10, 10] },
    },
    {
      name: 'HonorManip0.6', type: 'VLA',
      info: { model: 'HonorManip0.6', institution: 'Honor Robotics (荣耀机器人)', method: 'VLA (Vision-Language-Action) based' },
      s: { XMovePick: [10, 10, 9], BendPick: [10, 10, 10], Handover: [10, 9, 10], 'Mobile P&P': [8, 9, 7], Grasp: [10, 10, 10], XMoveBendPick: [9, 9, 10] },
    },
  ];

  /* ---------- Metric computation ---------- */
  function levelRate(model, levelIdx) {
    let sum = 0;
    for (const task of TASKS) sum += model.s[task][levelIdx];
    return (sum / (TASKS.length * ROLLOUTS)) * 100;
  }

  function computeRows() {
    const rows = MODELS.map((m) => {
      const l0 = levelRate(m, 0);
      const l1 = levelRate(m, 1);
      const l2 = levelRate(m, 2);
      const overall = (l0 + l1 + l2) / 3;
      return { name: m.name, type: m.type, info: m.info, l0, l1, l2, overall };
    });
    rows.sort((a, b) => b.overall - a.overall);
    return rows;
  }

  function fmt(v) {
    return v.toFixed(1);
  }

  const RANK_LABELS = ['1st', '2nd', '3rd'];

  function rankCell(i) {
    if (i < 3) {
      const variant = ['gold', 'silver', 'bronze'][i];
      return '<span class="rank-badge rank--' + variant + '" aria-label="' + RANK_LABELS[i] + '">' + (i + 1) + '</span>';
    }
    return '<span class="rank-num">#' + (i + 1) + '</span>';
  }

  /* ---------- Render ---------- */
  function render() {
    const body = document.getElementById('lbBody');
    if (!body) return;
    const rows = computeRows();

    body.innerHTML = rows
      .map((r, i) => {
        const cls = (i < 3 ? 'lb-row--top' : '') + (r.info ? ' lb-row--info' : '');
        // Rows with info are focusable so the pop-up is reachable by keyboard.
        const attrs = r.info ? ' data-row="' + i + '" tabindex="0"' : '';
        return (
          '<tr class="' + cls.trim() + '"' + attrs + '>' +
          '<td class="lb-rank">' + rankCell(i) + '</td>' +
          '<td class="sticky-col lb-name">' + r.name + '</td>' +
          '<td class="lb-type"><span class="type-pill">' + r.type + '</span></td>' +
          '<td class="lb-overall">' + fmt(r.overall) + '</td>' +
          '<td class="lb-num">' + fmt(r.l0) + '</td>' +
          '<td class="lb-num">' + fmt(r.l1) + '</td>' +
          '<td class="lb-num">' + fmt(r.l2) + '</td>' +
          '</tr>'
        );
      })
      .join('');

    const countEl = document.getElementById('lbCount');
    if (countEl) countEl.textContent = String(MODELS.length);

    bindInfoPopups(body, rows);
  }

  /* ---------- Info pop-up ---------- */
  const INFO_FIELDS = [['model', 'Model'], ['institution', 'Institution'], ['method', 'Method']];
  const POP_GAP = 14; // px between the pointer (or row) and the pop-up

  function bindInfoPopups(body, rows) {
    // Lives on <body> with fixed positioning: the table wrapper scrolls, so a
    // pop-up nested inside it would be clipped.
    const pop = document.createElement('div');
    pop.className = 'lb-pop';
    pop.id = 'lbPop';
    pop.setAttribute('role', 'tooltip');
    pop.hidden = true;
    document.body.appendChild(pop);

    function fill(info) {
      pop.textContent = '';
      for (const [key, label] of INFO_FIELDS) {
        if (!info[key]) continue;
        const line = document.createElement('div');
        line.className = 'lb-pop__line';
        const k = document.createElement('span');
        k.className = 'lb-pop__key';
        k.textContent = label + ': ';
        line.appendChild(k);
        line.appendChild(document.createTextNode(info[key]));
        pop.appendChild(line);
      }
    }

    function place(x, y) {
      const w = pop.offsetWidth;
      const h = pop.offsetHeight;
      let left = x + POP_GAP;
      let top = y + POP_GAP;
      if (left + w > window.innerWidth - 8) left = Math.max(8, x - POP_GAP - w);
      if (top + h > window.innerHeight - 8) top = Math.max(8, y - POP_GAP - h);
      pop.style.left = left + 'px';
      pop.style.top = top + 'px';
    }

    function infoRow(target) {
      const tr = target.closest ? target.closest('tr.lb-row--info') : null;
      return tr && body.contains(tr) ? tr : null;
    }

    function show(tr) {
      fill(rows[Number(tr.dataset.row)].info);
      tr.setAttribute('aria-describedby', pop.id);
      pop.hidden = false;
    }

    function hide() {
      pop.hidden = true;
    }

    body.addEventListener('mousemove', (e) => {
      const tr = infoRow(e.target);
      if (!tr) return hide();
      if (pop.hidden) show(tr);
      place(e.clientX, e.clientY);
    });
    body.addEventListener('mouseleave', hide);
    body.addEventListener('focusin', (e) => {
      const tr = infoRow(e.target);
      if (!tr) return;
      show(tr);
      const rect = tr.getBoundingClientRect();
      place(rect.left + 60, rect.bottom - POP_GAP + 4);
    });
    body.addEventListener('focusout', hide);
    window.addEventListener('scroll', hide, true);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', render);
  } else {
    render();
  }
})();
