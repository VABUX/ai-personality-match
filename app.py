import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Which AI Lab Fits Your Mind?",
    page_icon="🤖",
    layout="centered",
)

ITEMS = {
    "N1": "I get stressed out easily.",
    "N2": "I am relaxed most of the time.",
    "N3": "I worry about things.",
    "N4": "I seldom feel blue.",
    "N5": "I am easily disturbed.",
    "N6": "I get upset easily.",
    "N7": "I change my mood a lot.",
    "N8": "I have frequent mood swings.",
    "N9": "I get irritated easily.",
    "N10": "I often feel blue.",
    "E1": "I am the life of the party.",
    "E3": "I feel comfortable around people.",
    "E4": "I keep in the background.",
    "E5": "I start conversations.",
    "E7": "I talk to a lot of different people at parties.",
    "E9": "I don't mind being the center of attention.",
    "E10": "I am quiet around strangers.",
    "C4": "I make a mess of things.",
    "A4": "I sympathize with others' feelings.",
}

QUESTION_ICONS = {
    "N1": "😰",
    "N2": "😌",
    "N3": "😟",
    "N4": "🌤️",
    "N5": "⚡",
    "N6": "💢",
    "N7": "🎭",
    "N8": "🎢",
    "N9": "😤",
    "N10": "🌧️",
    "E1": "🎉",
    "E3": "🫂",
    "E4": "🥷",
    "E5": "💬",
    "E7": "🗣️",
    "E9": "🌟",
    "E10": "🤫",
    "C4": "🌪️",
    "A4": "💖",
}

SCALE_LABELS = {
    1: "1 - Disagree",
    2: "2 - Slightly Disagree",
    3: "3 - Neutral",
    4: "4 - Slightly Agree",
    5: "5 - Agree",
}

CATEGORY_INSIGHTS = {
    "Resilient": {
        "ai_lab": "Gemini (Google)",
        "ai_persona": "The Steady Ecosystem Builder",
        "image": "assets/robot_gemini.jpg",
        "tagline": "Calm under pressure, adaptable, and wired for seamless integration.",
        "summary": (
            "You approach AI with grounded confidence rather than hype or panic. "
            "Like Google Gemini's focus on weaving intelligence across everyday tools, "
            "you integrate AI pragmatically into existing workflows and stay composed "
            "when tech shifts fast."
        ),
        "strengths": [
            "Adopts new AI tools steadily without getting swept up in hype",
            "Connects AI smoothly into daily workflows and multi-step projects",
            "Stays calm and constructive when outputs need iteration",
        ],
        "reflection": (
            "Your steadiness makes you a natural anchor—where could you help "
            "more hesitant colleagues build confidence with AI?"
        ),
    },
    "Overcontroller": {
        "ai_lab": "Anthropic (Claude)",
        "ai_persona": "The Thoughtful Safety Architect",
        "image": "assets/robot_anthropic.jpg",
        "tagline": "Introspective, careful with nuance, and committed to getting it right.",
        "summary": (
            "You bring high care, restraint, and attention to risk. Like Anthropic's "
            "thoughtful, safety-first approach with Claude, you prefer clear prompts, "
            "strong guardrails, and verifying reasoning before trusting an output."
        ),
        "strengths": [
            "Spots edge cases, subtle flaws, and quality risks early",
            "Crafts structured, nuanced prompts and reviews outputs thoroughly",
            "Values depth, accuracy, and deliberate judgment over speed",
        ],
        "reflection": (
            "Careful scrutiny is your superpower—where might allowing yourself "
            "quick, imperfect AI drafts save you energy?"
        ),
    },
    "Undercontroller": {
        "ai_lab": "Grok (xAI)",
        "ai_persona": "The Unfiltered Maverick",
        "image": "assets/robot_grok.jpg",
        "tagline": "Spontaneous, candid, and fearless when pushing boundaries.",
        "summary": (
            "You thrive on immediacy, candor, and breaking convention. Like xAI's "
            "bold, unfiltered Grok style, you jump straight into experimentation—"
            "stress-testing limits, improvising on the fly, and challenging "
            "orthodoxies rather than following a rigid playbook."
        ),
        "strengths": [
            "Fast, fearless early adopter who learns by testing limits",
            "Direct questioning that uncovers unconventional ideas",
            "High creative momentum without getting stuck over-planning",
        ],
        "reflection": (
            "Your boldness unlocks fresh territory fast—what lightweight check "
            "would keep your fastest AI experiments on track?"
        ),
    },
    "Moderate": {
        "ai_lab": "OpenAI (ChatGPT)",
        "ai_persona": "The Everyday Explorer",
        "image": "assets/robot_openai.jpg",
        "tagline": "Balanced, versatile, and fluent across whatever the moment needs.",
        "summary": (
            "You adapt your style smoothly to whatever the task calls for. Like "
            "OpenAI's general-purpose ChatGPT ecosystem, you treat AI as an "
            "all-around daily collaborator—switching easily between brainstorming, "
            "writing, coding, and problem-solving."
        ),
        "strengths": [
            "Flexible generalist across creative and analytical tasks",
            "Balanced curiosity and skepticism without extremes",
            "Bridges technical and non-technical perspectives easily",
        ],
        "reflection": (
            "You adapt easily across use cases—which one high-leverage workflow "
            "could you go deeper on to turn casual AI use into an edge?"
        ),
    },
}


@st.cache_resource  # Model is loaded only once to reduce strain on CPU
def load_model_artifacts():
    pipeline = joblib.load("models/original_pipeline.joblib")
    label_encoder = joblib.load("models/original_label_encoder.joblib")
    return pipeline, label_encoder


pipeline, label_encoder = load_model_artifacts()

st.markdown(
    """
    <style>
    @keyframes floatOrbOne {
        0%, 100% { transform: translate(0px, 0px) scale(1); }
        50%      { transform: translate(42px, 28px) scale(1.08); }
    }
    @keyframes floatOrbTwo {
        0%, 100% { transform: translate(0px, 0px) scale(1); }
        50%      { transform: translate(-38px, -26px) scale(1.1); }
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    .stApp {
        background: #ffffff;
        color: #1d1d1f;
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        overflow-x: hidden;
    }
    .stApp::before,
    .stApp::after {
        content: "";
        position: fixed;
        width: 520px;
        height: 520px;
        border-radius: 50%;
        filter: blur(85px);
        opacity: 0.55;
        pointer-events: none;
        z-index: 0;
    }
    .stApp::before {
        background: radial-gradient(circle, #fbcfe8 0%, rgba(251, 207, 232, 0) 70%);
        top: -150px;
        right: -120px;
        animation: floatOrbOne 18s ease-in-out infinite;
    }
    .stApp::after {
        background: radial-gradient(circle, #e0e7ff 0%, rgba(224, 231, 255, 0) 70%);
        bottom: -150px;
        left: -130px;
        animation: floatOrbTwo 22s ease-in-out infinite;
    }
    .block-container {
        position: relative;
        z-index: 1;
        background: rgba(255, 255, 255, 0.88);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(29, 29, 31, 0.09);
        border-radius: 18px;
        padding: 2.2rem 2.4rem !important;
        margin-top: 2rem;
        margin-bottom: 2rem;
        box-shadow: 0 20px 56px rgba(15, 23, 42, 0.08), 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    h1, h2, h3 {
        color: #1d1d1f !important;
        letter-spacing: -0.02em;
    }
    /* Unified pink highlight (#db2777) for primary actions, progress & radio inputs */
    div[data-testid="stProgress"] > div > div > div > div {
        background-color: #db2777 !important;
    }
    button[kind="primary"] {
        background-color: #db2777 !important;
        border-color: #db2777 !important;
        color: #ffffff !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    button[kind="primary"]:hover:not(:disabled) {
        background-color: #be185d !important;
        border-color: #be185d !important;
    }
    div[data-baseweb="radio"] input:checked + div {
        border-color: #db2777 !important;
        background-color: #db2777 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Defining questions per slide
SLIDES = [
    ["E1", "E3", "E4", "E5", "E7", "E9"],
    ["E10", "C4", "A4", "N1", "N2", "N3", "N4"],
    ["N5", "N6", "N7", "N8", "N9", "N10"],
]

# Session state for navigation
if "slide" not in st.session_state:
    st.session_state.slide = 0
if "saved_demographics" not in st.session_state:
    st.session_state.saved_demographics = {"age": None, "gender": None, "hand": None}
if "saved_answers" not in st.session_state:
    st.session_state.saved_answers = {code: None for code in ITEMS}

def render_question(code: str):
    icon = QUESTION_ICONS[code]
    current = st.session_state.saved_answers[code]
    selected = st.radio(
        f"{icon} **{ITEMS[code]}**",
        options=[1, 2, 3, 4, 5],
        index=(current - 1) if current is not None else None,
        format_func=lambda x: SCALE_LABELS[x],
        horizontal=True,
        key=f"widget_{code}",
    )
    st.session_state.saved_answers[code] = selected


st.title("Which AI Lab Fits Your Mind?")
st.write(
    "Answer a few quick statements across 3 slides to discover which AI lab — "
    "**OpenAI**, **Anthropic**, **Gemini**, or **Grok** — matches your style."
)

# Progress bar across all 22 fields (3 demographics + 19 statements)
demo = st.session_state.saved_demographics
ans = st.session_state.saved_answers
total_fields = 3 + len(ITEMS)
completed_fields = (
    sum(v is not None for v in demo.values())
    + sum(v is not None for v in ans.values())
)
slide_idx = st.session_state.slide
st.progress(
    completed_fields / total_fields,
    text=f"Slide {slide_idx + 1} of 3  •  {completed_fields} / {total_fields} completed",
)

if slide_idx == 0:
    st.subheader("1. About You")
    col1, col2, col3 = st.columns(3)
    with col1:
        demo["age"] = st.number_input(
            "Age",
            min_value=13,
            max_value=100,
            value=demo["age"],
            step=1,
            placeholder="Enter age...",
            key="widget_age",
        )
    with col2:
        gender_opts = ["Male", "Female", "Other"]
        demo["gender"] = st.selectbox(
            "Gender",
            options=gender_opts,
            index=gender_opts.index(demo["gender"]) if demo["gender"] in gender_opts else None,
            placeholder="Select gender...",
            key="widget_gender",
        )
    with col3:
        hand_opts = ["Right", "Left", "Both"]
        demo["hand"] = st.selectbox(
            "Dominant Hand",
            options=hand_opts,
            index=hand_opts.index(demo["hand"]) if demo["hand"] in hand_opts else None,
            placeholder="Select hand...",
            key="widget_hand",
        )

    st.subheader("2. Social Energy & Style")
    st.caption("Rate each statement from 1 (Disagree) to 5 (Agree).")
    for code in SLIDES[0]:
        render_question(code)

    slide_ready = (
        demo["age"] is not None
        and demo["gender"] is not None
        and demo["hand"] is not None
        and all(ans[c] is not None for c in SLIDES[0])
    )
elif slide_idx == 1:
    st.subheader("Work Style & Emotional Balance")
    st.caption("Rate each statement from 1 (Disagree) to 5 (Agree).")
    for code in SLIDES[1]:
        render_question(code)

    slide_ready = all(ans[c] is not None for c in SLIDES[1])
else:
    st.subheader("Emotional Steadiness & Stress Response")
    st.caption("Rate each statement from 1 (Disagree) to 5 (Agree).")
    for code in SLIDES[2]:
        render_question(code)

    slide_ready = all(ans[c] is not None for c in SLIDES[2])

all_answered = (
    demo["age"] is not None
    and demo["gender"] is not None
    and demo["hand"] is not None
    and all(v is not None for v in ans.values())
)

st.divider()
nav_left, nav_right = st.columns([1, 1])
with nav_left:
    if slide_idx > 0:
        if st.button("← Back", use_container_width=True):
            st.session_state.slide -= 1
            st.rerun()

submitted = False
with nav_right:
    if slide_idx < 2:
        if st.button("Next →", type="primary", disabled=not slide_ready, use_container_width=True):
            st.session_state.slide += 1
            st.rerun()
    else:
        submitted = st.button(
            "Predict My AI Match",
            type="primary",
            disabled=not all_answered,
            use_container_width=True,
        )

if not slide_ready:
    st.caption("Please complete all fields on this slide to continue.")

age = demo["age"]
gender = demo["gender"]
hand = demo["hand"]
answers = ans

@st.dialog("Your AI Adoption Persona", width="large")
def show_result_dialog(pred_label: str):
    info = CATEGORY_INSIGHTS.get(pred_label, CATEGORY_INSIGHTS["Moderate"])

    st.success(f"### {info['ai_lab']} — **{info['ai_persona']}**")

    img_col, text_col = st.columns([1, 1.35])
    with img_col:
        st.image(info["image"], use_container_width=True)
    with text_col:
        st.markdown(f"*{info['tagline']}*")
        st.write(info["summary"])
        st.markdown("**How You Work With AI:**")
        for item in info["strengths"]:
            st.markdown(f"- {item}")

    st.info(f"**Reflect:** {info['reflection']}")
    st.caption("For self-reflection and fun — powered by our personality classifier.")


def trigger_confetti():
    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            const canvas = doc.createElement("canvas");
            canvas.style.position = "fixed";
            canvas.style.top = "0";
            canvas.style.left = "0";
            canvas.style.width = "100vw";
            canvas.style.height = "100vh";
            canvas.style.pointerEvents = "none";
            canvas.style.zIndex = "999999";
            doc.body.appendChild(canvas);

            const ctx = canvas.getContext("2d");
            canvas.width = window.parent.innerWidth;
            canvas.height = window.parent.innerHeight;

            const colors = ["#38bdf8", "#a855f7", "#f43f5e", "#facc15", "#34d399", "#fb923c"];
            const pieces = Array.from({ length: 130 }, () => ({
                x: Math.random() * canvas.width,
                y: Math.random() * -canvas.height * 0.5,
                w: 7 + Math.random() * 6,
                h: 5 + Math.random() * 6,
                vx: (Math.random() - 0.5) * 4,
                vy: 3 + Math.random() * 4.5,
                rot: Math.random() * Math.PI * 2,
                vRot: (Math.random() - 0.5) * 0.2,
                color: colors[Math.floor(Math.random() * colors.length)]
            }));

            let frame = 0;
            function draw() {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                for (const p of pieces) {
                    p.x += p.vx;
                    p.y += p.vy;
                    p.rot += p.vRot;
                    ctx.save();
                    ctx.translate(p.x, p.y);
                    ctx.rotate(p.rot);
                    ctx.fillStyle = p.color;
                    ctx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
                    ctx.restore();
                }
                frame++;
                if (frame < 160) {
                    requestAnimationFrame(draw);
                } else {
                    canvas.remove();
                }
            }
            requestAnimationFrame(draw);
        })();
        </script>
        """,
        height=0,
    )


if submitted:
    row = {
        "N6": answers["N6"],
        "N8": answers["N8"],
        "N7": answers["N7"],
        "N1": answers["N1"],
        "N9": answers["N9"],
        "N10": answers["N10"],
        "N3": answers["N3"],
        "N5": answers["N5"],
        "E3": answers["E3"],
        "N2": answers["N2"],
        "E5": answers["E5"],
        "N4": answers["N4"],
        "E7": answers["E7"],
        "E4": answers["E4"],
        "age": age,
        "C4": answers["C4"],
        "E1": answers["E1"],
        "A4": answers["A4"],
        "E10": answers["E10"],
        "E9": answers["E9"],
        "gender": gender,
        "hand": hand,
    }
    input_df = pd.DataFrame([row])

    pred_idx = pipeline.predict(input_df)[0]
    pred_label = label_encoder.inverse_transform([pred_idx])[0]

    trigger_confetti()
    show_result_dialog(pred_label)
