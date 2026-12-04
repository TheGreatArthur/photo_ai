from pathlib import Path

import gradio as gr

from .engine import parse

EXAMPLES = [
    'cardinalis',
    'poisson jaune vif',
    'poisson transparent',
    'petit poisson rouge et bleu fluo',
    'poisson noir avec la queue rouge',
    'coridoras',
    'poisson-chat tacheté du Brésil',
    'poisson d\'Afrique pas agressif',
    'poisson bleu mais pas rouge',
    'a fish with long veil fins',
]


def card(species: dict, result: dict, rank: int) -> str:
    s = species
    reasons = ''.join(f'<li>{r}</li>' for r in result['reasons'][:6])
    return (
        f"<div style='padding:10px 14px;border:1px solid #2a4a6b;border-radius:10px;margin-bottom:8px'>"
        f"<b>{rank}. {s['nom_commun']['fr']}</b> — <i>{s['nom_scientifique']}</i>"
        f" <span style='opacity:.7'>({s['nom_commun'].get('en') or ''})</span><br>"
        f"<small>{s['famille']} · genre {s['genre']} · {s['zone_geo']} · {s['taille_cm']} cm · {s['regime']} · "
        f"{s['comportement']} · score {result['score']:.2f}</small>"
        f"<ul style='margin:4px 0 0 0;font-size:12px'>{reasons}</ul></div>"
    )


def build_demo(engine, data_dir: Path, k: int = 6) -> gr.Blocks:
    species = engine.species
    images = Path(data_dir) / 'images'

    def render(results):
        gallery = [
            (str(images / r['photo']), f"{n}. {species[r['index']]['nom_commun']['fr']} ({r['score']:.2f})")
            for n, r in enumerate(results, 1)
        ]
        html = ''.join(card(species[r['index']], r, n) for n, r in enumerate(results, 1))
        return gallery, html

    def by_text(query, mode):
        if not query or not query.strip():
            return [], '', {}
        results = engine.search(query, k=k, mode=mode)
        if not results:
            return [], '<p><b>Aucun résultat</b> : la requête ne ressemble à aucune espèce de la galerie.</p>', parse(query).summary()
        gallery, html = render(results)
        return gallery, html, results[0]['parsed'] or {}

    def by_image(image):
        if image is None:
            return [], ''
        return render(engine.search_image(image, k=k))

    with gr.Blocks(title='Galerie de poissons en langage naturel') as demo:
        gr.Markdown('# Galerie de poissons en langage naturel\nNom commun, nom scientifique, genre, couleurs, description, critères de fiche, négation…')
        with gr.Tab('Recherche par texte'):
            with gr.Row():
                query = gr.Textbox(label='Requête', placeholder='ex. petit poisson rouge et bleu fluo', scale=4)
                mode = gr.Radio(['hybride', 'visuel'], value='hybride', label='Mode', scale=1)
            gr.Examples(EXAMPLES, inputs=query)
            button = gr.Button('Chercher', variant='primary')
            parsed = gr.JSON(label='Requête comprise')
            out_gallery = gr.Gallery(label='Résultats (une fiche par espèce)', columns=6, height=260)
            out_html = gr.HTML()
            button.click(by_text, [query, mode], [out_gallery, out_html, parsed])
            query.submit(by_text, [query, mode], [out_gallery, out_html, parsed])
        with gr.Tab('Recherche par image'):
            image = gr.Image(type='pil', label='Photo d\'un poisson')
            img_button = gr.Button('Trouver les espèces qui ressemblent', variant='primary')
            img_gallery = gr.Gallery(label='Résultats', columns=6, height=260)
            img_html = gr.HTML()
            img_button.click(by_image, image, [img_gallery, img_html])
    return demo
