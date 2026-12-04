const EXAMPLES = [
  'cardinalis',
  'poisson jaune vif',
  'poisson transparent',
  'petit poisson rouge et bleu fluo',
  'poisson noir avec la queue rouge',
  'coridoras',
  'poisson-chat tacheté du Brésil',
  "poisson d'Afrique pas agressif",
  'poisson bleu mais pas rouge',
  'a fish with long veil fins',
];

const $ = (s) => document.querySelector(s);
const results = $('#results');
const template = $('#card');

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

function render(cards, title, ranked) {
  $('#title').textContent = title;
  results.replaceChildren();
  if (!cards.length) {
    results.append(el('p', 'Aucun résultat : la requête ne ressemble à aucune espèce de la galerie. Essayez un nom, une couleur ou une forme de poisson.', 'empty'));
    return;
  }
  const max = Math.max(...cards.map((c) => c.score ?? 0), 1e-9);
  cards.forEach((c, i) => {
    const node = template.content.cloneNode(true);
    const img = node.querySelector('img');
    img.src = c.photo;
    img.alt = `${c.nom} (${c.nom_scientifique})`;
    node.querySelector('.rank').textContent = ranked ? `#${i + 1}` : '';
    const dots = node.querySelector('.dots');
    c.photos.forEach((src, j) => {
      const dot = el('button');
      dot.type = 'button';
      dot.setAttribute('aria-label', `photo ${j + 1}`);
      if (src === c.photo) dot.classList.add('on');
      dot.onclick = () => {
        img.src = src;
        dots.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b === dot));
        credit(node.credit, c.credits[j]);
      };
      dots.append(dot);
    });
    node.querySelector('.name').textContent = c.nom;
    node.querySelector('.sci').textContent = c.nom_scientifique;
    node.querySelector('.en').textContent = c.nom_en || '';
    const tags = node.querySelector('.tags');
    [c.famille, `genre ${c.genre}`, c.zone, `${c.taille_cm} cm`, c.regime, c.comportement, c.mode_vie, c.uicn && `UICN ${c.uicn}`]
      .filter(Boolean)
      .forEach((t) => tags.append(el('li', t)));
    if (c.score != null) {
      const score = node.querySelector('.score');
      score.hidden = false;
      score.querySelector('.bar').style.setProperty('--w', `${Math.max(4, (100 * c.score) / max)}%`);
      score.querySelector('span').textContent = c.score.toFixed(2);
    }
    if (c.raisons.length) {
      const why = node.querySelector('.why');
      why.hidden = false;
      c.raisons.slice(0, 8).forEach((r) => why.querySelector('ul').append(el('li', r)));
    }
    if (c.description) {
      const desc = node.querySelector('.desc');
      desc.hidden = false;
      desc.querySelector('p').textContent = c.description;
    }
    const article = node.querySelector('.card');
    node.credit = node.querySelector('.credit');
    credit(node.credit, c.credits[Math.max(0, c.photos.indexOf(c.photo))]);
    results.append(node);
    article.dataset.index = i;
  });
}

function credit(node, info) {
  node.replaceChildren();
  if (!info) return;
  const a = el('a', `Photo : ${info.auteur || 'inconnu'} · ${info.licence || ''}`);
  a.href = info.source || '#';
  a.target = '_blank';
  a.rel = 'noopener';
  node.append(a);
}

function showParsed(parsed) {
  const box = $('#parsed');
  box.replaceChildren();
  if (!parsed) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  box.append(el('b', 'Requête comprise :'));
  if (parsed['texte visuel']) box.append(el('span', `visuel « ${parsed['texte visuel']} »`, 'pill'));
  parsed['critères'].forEach((c) => box.append(el('span', c, c.startsWith('NON') ? 'pill neg' : 'pill')));
  parsed['à exclure (visuel)'].forEach((c) => box.append(el('span', `sans « ${c} »`, 'pill neg')));
}

async function search(q) {
  const mode = document.querySelector('input[name=mode]:checked').value;
  $('#title').textContent = 'Recherche…';
  const res = await fetch(`/api/search?${new URLSearchParams({ q, mode, k: 6 })}`);
  const data = await res.json();
  showParsed(data.comprise);
  render(data.resultats, `Résultats pour « ${q} » (${mode})`, true);
}

async function searchImage(file) {
  const body = new FormData();
  body.append('file', file);
  $('#title').textContent = 'Recherche…';
  showParsed(null);
  const res = await fetch('/api/search-image', { method: 'POST', body });
  const data = await res.json();
  render(data.resultats, `Espèces qui ressemblent à « ${file.name} »`, true);
}

$('#search').addEventListener('submit', (e) => {
  e.preventDefault();
  const q = $('#q').value.trim();
  if (q) search(q);
});

EXAMPLES.forEach((q) => {
  const b = el('button', q);
  b.type = 'button';
  b.onclick = () => {
    $('#q').value = q;
    search(q);
  };
  $('#examples').append(b);
});

const drop = $('#drop');
$('#file').addEventListener('change', (e) => e.target.files[0] && searchImage(e.target.files[0]));
drop.addEventListener('dragover', (e) => {
  e.preventDefault();
  drop.classList.add('over');
});
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  if (e.dataTransfer.files[0]) searchImage(e.dataTransfer.files[0]);
});

fetch('/api/status')
  .then((r) => r.json())
  .then((s) => {
    const status = $('#status');
    status.textContent = s.fine_tune ? 'modèle affiné (LoRA) chargé' : 'modèle de base (pas encore affiné)';
    status.classList.toggle('ok', s.fine_tune);
  });

fetch('/api/species')
  .then((r) => r.json())
  .then((cards) => render(cards, 'Toutes les espèces', false));
