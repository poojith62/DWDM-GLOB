import streamlit as st
import pandas as pd
import tempfile
import weka.core.jvm as jvm
from weka.core.converters import Loader, Saver
from weka.classifiers import Classifier, Evaluation
from weka.core.classes import Random
from weka.core.dataset import Instance

# ✅ Start JVM safely
try:
    jvm.start(packages=True, max_heap_size="2g")
except:
    pass

st.set_page_config(page_title="Weka Trainer", layout="wide")
st.title("🤖 Train Dataset with Weka (CSV → ARFF Auto-Converter)")

st.markdown("""
Upload a dataset to train using Weka algorithms.

- If you upload an **ARFF** file → it loads directly.  
- If you upload or paste **CSV** → it automatically converts to ARFF internally.
""")

# --- Step 1: Dataset Upload / Input ---
option = st.radio("Dataset Input Method", ["Upload CSV/ARFF", "Type CSV Data"])

data = None
tmp_arff_path = None # To store path for ARFF conversion

if option == "Upload CSV/ARFF":
    uploaded_file = st.file_uploader("Upload Dataset", type=["csv", "arff"])
    if uploaded_file:
        # Step 1: Write uploaded content to a temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name) as tmp:
            file_bytes = uploaded_file.read()
            tmp.write(file_bytes)
            tmp.flush()
            tmp.close()
            tmp_path = tmp.name

        # ✅ Double-check that file actually has data
        if len(file_bytes) == 0:
            st.error("❌ Uploaded file is empty! Please upload a valid CSV/ARFF file.")
        else:
            # Step 2: Load the file (which is now closed)
            try:
                if uploaded_file.name.endswith(".arff"):
                    loader = Loader(classname="weka.core.converters.ArffLoader")
                    data = loader.load_file(tmp_path)
                    data.class_is_last()
                    st.success("✅ ARFF file loaded successfully!")
                else:
                    # It's a CSV, load it
                    loader = Loader(classname="weka.core.converters.CSVLoader")
                    data = loader.load_file(tmp_path)
                    data.class_is_last()
                    
                    # Also save an ARFF version for reference if needed
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".arff") as tmp_arff:
                        saver = Saver(classname="weka.core.converters.ArffSaver")
                        saver.save_file(data, tmp_arff.name)
                        tmp_arff_path = tmp_arff.name
                    st.success("✅ CSV successfully loaded and converted to ARFF!")
            
            except Exception as e:
                st.error(f"❌ Error loading file: {e}")
                st.exception(e)


elif option == "Type CSV Data":
    csv_text = st.text_area("Paste CSV data below:")
    if csv_text.strip():
        tmp_path = None
        # Step 1: Write text to temp file, flush, and close it
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                tmp.write(csv_text.encode("utf-8"))
                tmp.flush() # <-- IMPORTANT: Flush buffer to disk
                tmp_path = tmp.name
            # <-- The 'with' block is now exited, so tmp is closed.

            # Step 2: NOW load the closed file
            if tmp_path:
                loader = Loader(classname="weka.core.converters.CSVLoader")
                data = loader.load_file(tmp_path)
                data.class_is_last()
                
                # Also save an ARFF version
                with tempfile.NamedTemporaryFile(delete=False, suffix=".arff") as tmp_arff:
                    saver = Saver(classname="weka.core.converters.ArffSaver")
                    saver.save_file(data, tmp_arff.name)
                    tmp_arff_path = tmp_arff.name
                st.success("✅ CSV text successfully converted to ARFF format!")

        except Exception as e:
            st.error(f"❌ Error processing CSV text: {e}")
            st.exception(e)


# --- Step 2: Choose Algorithm ---
if data:
    algo = st.selectbox(
        "Select Algorithm",
        [
            "weka.classifiers.trees.J48",
            "weka.classifiers.trees.RandomForest",
            "weka.classifiers.bayes.NaiveBayes",
            "weka.classifiers.functions.Logistic",
            "weka.classifiers.lazy.IBk",
        ],
    )

    if st.button("🚀 Train Model"):
        try:
            classifier = Classifier(classname=algo)
            evaluation = Evaluation(data)
            evaluation.crossvalidate_model(classifier, data, 10, Random(1))

            st.subheader("📊 Model Summary")
            st.text(evaluation.summary())
            st.write(f"✅ Accuracy: {evaluation.percent_correct:.2f}%")

            # Build final classifier
            classifier.build_classifier(data)
            st.session_state["classifier"] = classifier
            st.session_state["data"] = data
            st.success("Model trained successfully!")

        except Exception as e:
            st.error(f"❌ Error during training: {e}")
            st.exception(e)

# --- Step 3: Prediction Section ---
if "classifier" in st.session_state and "data" in st.session_state:
    st.divider()
    st.subheader("🔍 Make a Prediction")

    classifier = st.session_state["classifier"]
    data = st.session_state["data"]

    try:
        test_input = []
        for attr in list(data.attributes())[:-1]:  # exclude class
            if attr.is_nominal:
                val = st.selectbox(f"{attr.name} (nominal)", list(attr.values))
                idx = list(attr.values).index(val)
                test_input.append(float(idx))
            else:
                val = st.number_input(f"{attr.name} (numeric)", value=0.0)
                test_input.append(float(val))

        if st.button("Predict"):
            inst = Instance.create_instance(test_input + [0.0])  # add dummy class value
            inst.dataset = data
            pred = classifier.classify_instance(inst)
            pred_label = data.class_attribute.value(int(pred))
            st.success(f"✅ Predicted Class: **{pred_label}**")
            
    except Exception as e:
        st.error(f"❌ Error during prediction: {e}")
        st.exception(e)

# --- Stop JVM when app exits ---
# Note: A graceful JVM stop is complex in Streamlit's execution model.
# The 'try/except' at the start is usually sufficient for re-runs.
st.sidebar.info("Built with Streamlit + Weka (python-weka-wrapper3)")