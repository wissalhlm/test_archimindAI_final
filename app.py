import streamlit as st
import base64
import zlib
import urllib.parse

# --- IMPORTS DES MODULES DE L'ÉQUIPE ---
import json

from src.pipeline import analyze, design, render
from src.generators.report_generator import generate_markdown_report
from src.ml import classifier as ml_classifier
from src.ml.paths import METRICS_PATH, REPORTS_DIR

st.set_page_config(page_title="ArchMind AI", page_icon="🧠", layout="wide")

# ==========================================
# FONCTION D'AFFICHAGE ULTRA-ROBUSTE (KROKI.IO)
# ==========================================
def afficher_diagramme_mermaid(code_mermaid):
    """
    Encode le code Mermaid en base64 et utilise l'API Kroki.io 
    pour générer une image SVG parfaite, sans bug d'affichage.
    """
    try:
        # 1. Encodage du texte en base64 (méthode officielle Kroki)
        compressed = zlib.compress(code_mermaid.encode('utf-8'), 9)
        encoded = base64.urlsafe_b64encode(compressed).decode('ascii')
        
        # 2. Création de l'URL de l'image
        url = f"https://kroki.io/mermaid/svg/{encoded}"
        
        # 3. Affichage de l'image avec Streamlit
        st.image(url, use_container_width=True)
    except Exception as e:
        st.error(f"Erreur de génération du diagramme : {e}")
        st.code(code_mermaid, language="mermaid")

# --- INITIALISATION DE LA MÉMOIRE ---
if "started" not in st.session_state:
    st.session_state.started = False
if "model" not in st.session_state:
    st.session_state.model = None

# ==========================================
# 1. PAGE D'ACCUEIL
# ==========================================
if not st.session_state.started:
    st.markdown("""
        <style>
        .title { font-size: 4em; font-weight: bold; color: #4A90E2; text-align: center; margin-bottom: 0; }
        .subtitle { font-size: 1.3em; text-align: center; color: #555; margin-bottom: 2em; }
        .feature-box { padding: 20px; border-radius: 10px; background-color: #f8f9fa; border-left: 5px solid #4A90E2; margin-bottom: 10px; height: 100%; }
        .feature-box h3 { color: #333; margin-top: 0; }
        </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<p class="title">🧠 ArchMind AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Transformez votre idée en architecture logicielle structurée, visualisable et justifiée.</p>', unsafe_allow_html=True)
    
    st.write("")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="feature-box"><h3>🤖 1. Analyse IA</h3><p>Extraction automatique des besoins fonctionnels et non-fonctionnels.</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="feature-box"><h3>🧪 2. Machine Learning</h3><p>Un classifieur entraîné sur des exigences réelles vérifie chaque besoin.</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="feature-box"><h3>🏗️ 3. Architecture</h3><p>Proposition et comparaison chiffrée des styles architecturaux.</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="feature-box"><h3>📊 4. Visualisation</h3><p>Génération de diagrammes C4, de composants et de séquence.</p></div>', unsafe_allow_html=True)
    
    st.write("")
    st.write("")
    _, col_btn, _ = st.columns([1, 1, 1])
    with col_btn:
        if st.button("🚀 Commencer la conception", type="primary", use_container_width=True):
            st.session_state.started = True
            st.rerun()

# ==========================================
# 2. APPLICATION PRINCIPALE
# ==========================================
else:
    with st.sidebar:
        st.title("🧠 ArchMind AI")
        if st.button("🏠 Retour à l'accueil", use_container_width=True):
            st.session_state.started = False
            st.session_state.model = None 
            st.rerun()
        st.divider()
        st.info("💡 **Astuce :** Décrivez votre projet avec le plus de détails possible.")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "1. Description", "2. Analyse des besoins", "3. Architecture proposée",
        "4. Diagrammes", "5. Rapport", "6. Modèle ML"
    ])

    # --- ONGLET 1 ---
    with tab1:
        st.header("Décrivez votre projet")
        user_input = st.text_area("Langage naturel :", height=200, placeholder="Ex: Je souhaite développer une plateforme e-learning...")
        
        if st.button("🚀 Analyser et générer l'architecture", type="primary"):
            if user_input.strip():
                try:
                    with st.spinner("1/2 : Analyse des besoins (LLM + classifieur ML)..."):
                        requirements = analyze(user_input)
                    with st.spinner("2/2 : Conception, comparaison et validation de l'architecture..."):
                        model = render(design(requirements))
                        st.session_state.model = model
                    st.success("✅ Architecture générée avec succès !")
                    st.balloons()
                except Exception as e:
                    st.error(f"Une erreur est survenue : {e}")
            else:
                st.warning("Veuillez entrer une description.")

    model = st.session_state.model

    # --- ONGLET 2 ---
    with tab2:
        st.header("Besoins extraits")
        if model:
            st.write(f"**Projet :** {model.requirements.project_name}")
            st.write(f"**Résumé :** {model.requirements.summary}")
            st.subheader("Besoins fonctionnels")
            for req in model.requirements.functional:
                st.write(f"- **[{req.id}]** {req.description} *(Priorité: {req.priority.value})*")
            if model.requirements.non_functional:
                st.subheader("Besoins non-fonctionnels")
                for req in model.requirements.non_functional:
                    st.write(f"- **[{req.id}]** {req.description} *(Catégorie: {req.category.value})*")
            if model.requirements.questions:
                st.warning("⚠️ **Informations manquantes :**")
                for q in model.requirements.questions:
                    st.write(f"- {q.question}")
            st.subheader("Second avis du modèle de Machine Learning")
            ml_items = model.requirements.ml_classification
            if ml_items:
                llm_view = {r.id: "Fonctionnel" for r in model.requirements.functional}
                llm_view.update({r.id: f"Non fonctionnel ({r.category.value})" for r in model.requirements.non_functional})
                st.dataframe([{
                    "Besoin": c.requirement_id,
                    "Avis du LLM": llm_view.get(c.requirement_id, "-"),
                    "Classe ML": c.ml_label_name,
                    "Confiance": f"{c.confidence:.0%}",
                    "Statut": "✅ Accord" if c.agrees_with_llm else ("⚠️ Alerte" if c.alert else "❔ ML incertain"),
                } for c in ml_items], use_container_width=True, hide_index=True)
                for c in ml_items:
                    if c.alert:
                        st.warning(f"**{c.requirement_id}** : {c.alert}")
            else:
                st.info("Classifieur ML indisponible : lancez `python -m src.ml.train` pour entraîner le modèle.")
        else:
            st.info("👈 Veuillez d'abord analyser un projet dans l'onglet 1.")

    # --- ONGLET 3 ---
    with tab3:
        st.header("Comparaison des solutions")
        if model:
            st.subheader(f"Style retenu par le moteur : {model.style.name.value.replace('_', ' ').title()}")
            st.write(model.style.justification)
            comparaison = model.comparisons[0]
            st.subheader(f"Sujet : {comparaison.subject}")
            recommended_name = comparaison.recommended.replace("_", " ").title()
            st.success(f"Recommandation : **{recommended_name}**")
            st.write(f"*Justification :* {comparaison.rationale}")
            data_table = []
            for i in range(len(comparaison.options[0].scores)):
                row = {"Critère": comparaison.options[0].scores[i].criterion}
                for option in comparaison.options:
                    score = option.scores[i].score
                    comment = option.scores[i].comment
                    option_name = option.option.replace("_", " ").title()
                    row[option_name] = f"{score}/5 ({comment})"
                data_table.append(row)
            data_table.append({"Critère": "Total pondéré", **{o.option.replace("_", " ").title(): f"{o.total}/5" for o in comparaison.options}})
            st.table(data_table)
            st.subheader("Validation de cohérence")
            if model.validation:
                if model.validation.is_valid:
                    st.success("Modèle cohérent : aucune erreur bloquante.")
                else:
                    st.error("Le modèle contient des erreurs.")
                icons = {"error": "❌", "warning": "⚠️", "info": "ℹ️"}
                for issue in model.validation.issues:
                    st.write(f"{icons.get(issue.severity.value, '-')} {issue.message}")
        else:
            st.info("👈 Veuillez d'abord analyser un projet dans l'onglet 1.")

    # --- ONGLET 4 : DIAGRAMMES ---
    with tab4:
        st.header("Diagrammes Techniques")
        if model:
            d_tab1, d_tab2, d_tab3 = st.tabs(["C4 Container", "UML Component", "UML Sequence"])
            
            with d_tab1:
                st.subheader("Diagramme C4 Container")
                c4_code = model.diagrams.c4_container
                afficher_diagramme_mermaid(c4_code)
                
            with d_tab2:
                st.subheader("Diagramme UML de Composants")
                comp_code = model.diagrams.component
                afficher_diagramme_mermaid(comp_code)
                
            with d_tab3:
                st.subheader("Diagramme UML de Séquence")
                st.write("Scénario : Connexion d'un utilisateur")
                seq_code = model.diagrams.sequence
                afficher_diagramme_mermaid(seq_code)
        else:
            st.info("👈 Veuillez d'abord analyser un projet dans l'onglet 1.")

    # --- ONGLET 5 ---
    with tab5:
        st.header("Rapport Final")
        if model:
            report_text = generate_markdown_report(model)
            with st.expander("Afficher / Masquer l'aperçu", expanded=True):
                st.markdown(report_text)
            st.divider()
            st.download_button(
                label="📥 Télécharger le rapport (Markdown)",
                data=report_text,
                file_name=f"rapport_{model.requirements.project_name.lower().replace(' ', '_')}.md",
                mime="text/markdown",
                type="primary"
            )
        else:
            st.info("👈 Veuillez d'abord analyser un projet dans l'onglet 1.")

    # --- ONGLET 6 : MODÈLE ML ---
    with tab6:
        st.header("Classifieur d'exigences (Machine Learning)")
        if METRICS_PATH.exists():
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            deployed = metrics["modele_deploye"]
            st.write("**Modèle déployé :** TF-IDF (mots + caractères) + SVM linéaire, entraîné sur "
                     f"{deployed['donnees']['total_entrainement_final']} exigences (anglais Promise+ et français).")
            c1, c2, c3 = st.columns(3)
            cv = deployed["validation_croisee_francais"]
            c1.metric("Fonctionnel / non fonctionnel (FR)", f"{cv['accuracy_fonctionnel_vs_nf']:.0%}")
            c2.metric("5 catégories projet (FR)", f"{cv['accuracy_5_categories']:.0%}")
            c3.metric("12 classes (FR)", f"{cv['accuracy']:.0%}")
            if "baseline_anglais" in metrics:
                st.subheader("Comparaison des modèles (Promise+, anglais, validation croisée 10 folds)")
                st.table([{"Modèle": name.replace("_", " "), "Accuracy": r["accuracy"], "F1 pondéré": r["f1_pondere"],
                           "F1 macro": r["f1_macro"]} for name, r in metrics["baseline_anglais"]["modeles"].items()])
            st.subheader("Matrices de confusion")
            m1, m2 = st.columns(2)
            for col, image, legend in ((m1, "baseline_en_confusion_matrix.png", "Anglais (CV 10 folds)"),
                                       (m2, "francais_confusion_matrix.png", "Français (test strict)")):
                if (REPORTS_DIR / image).exists():
                    col.image(str(REPORTS_DIR / image), caption=legend)
        else:
            st.info("Aucune métrique : lancez `python -m src.ml.train`.")

        st.subheader("Tester une exigence")
        sample = st.text_input("Exigence :", placeholder="Ex : Le système doit répondre en moins de 2 secondes")
        if sample.strip():
            if ml_classifier.is_available():
                p = ml_classifier.get_classifier().predict([sample.strip()])[0]
                st.write(f"**Classe :** {p.label_name} ({'fonctionnelle' if p.functional else 'non fonctionnelle'})"
                         f" — confiance {p.confidence:.0%}")
                st.caption("Top 3 : " + ", ".join(f"{ml_classifier.LABEL_FR.get(c, c)} {v:.0%}" for c, v in p.top3))
            else:
                st.warning("Modèle non entraîné : lancez `python -m src.ml.train`.")
