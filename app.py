from flask import (
    Flask, render_template, request, jsonify,
    redirect, url_for, send_file
)
from flask_cors import CORS
import io
import os
import re
import sqlite3
import uuid
from datetime import datetime as DateTime
from pathlib import Path
from werkzeug.utils import secure_filename

from config import (
    UPLOAD_FOLDER,
    ALLOWED_EXTENSIONS,
    MAX_CONTENT_LENGTH,
    DATABASE_PATH,
    FOOD_CATEGORIES,
    REPORTS_FOLDER,
    SECRET_KEY,
    DEBUG
)

from ml.detector import detector
from ml.fusion import fusion
from ml.knowledge_base import kb
from ml.ftir_detector import ftir_detector
from ml.pepper_detector import black_pepper_detector
from ml.milk_detector import predict as milk_predict
from ml.new_food_detector import chilli_detector, cinnamon_detector
from ml.butter_detector import butter_detector
from ml.experimental_butter_detector import experimental_butter_detector
from ml.experimental_butter_pipeline import EXPERIMENTAL_STATUS_TEXT
from ml.honey_detector import (
    honey_detector,
    RESEARCH_DISCLOSURE as HONEY_RESEARCH_DISCLOSURE,
)
from ml.honey_features import (
    HONEY_WAVELENGTH_COLUMNS,
    coerce_spectral_input,
)


app = Flask(__name__)
app.secret_key = SECRET_KEY
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

CORS(app)


# =====================================================
# DIRECTORY SETUP
# =====================================================

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)


def ensure_database():
    """Initialize SQLite schema and seed data if tables are missing."""
    needs_init = not DATABASE_PATH.exists()
    if not needs_init:
        conn = sqlite3.connect(str(DATABASE_PATH))
        try:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='food_samples'"
            ).fetchone()
            needs_init = row is None
        finally:
            conn.close()

    if needs_init:
        from init_db import init_database
        init_database()


ensure_database()


# =====================================================
# DATABASE FUNCTIONS
# =====================================================

def get_db():
    """Create database connection."""
    conn = sqlite3.connect(str(DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def allowed_file(filename):
    """Check whether uploaded file extension is allowed."""
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def init_sample_user():
    """Create or retrieve default demo user."""
    conn = get_db()

    try:
        cursor = conn.cursor()
        cursor.execute(
            'SELECT id FROM users WHERE username = ?',
            ('demo_user',)
        )

        user = cursor.fetchone()

        if not user:
            cursor.execute(
                'INSERT INTO users (username, email) VALUES (?, ?)',
                ('demo_user', 'demo@foodsafety.local')
            )
            conn.commit()

            cursor.execute(
                'SELECT id FROM users WHERE username = ?',
                ('demo_user',)
            )
            user = cursor.fetchone()

        return user['id']

    finally:
        conn.close()


# =====================================================
# HOME PAGE
# =====================================================

@app.route('/')
def index():
    return render_template(
        'index.html',
        food_categories=FOOD_CATEGORIES
    )


# =====================================================
# FTIR SPECTRAL ANALYSIS
# =====================================================

@app.route('/ftir-analysis', methods=['GET', 'POST'])
def ftir_analysis():

    if request.method == 'GET':
        return render_template(
            'ftir_analysis.html',
            results=None,
            error=None
        )

    csv_path = None

    try:
        if 'ftir_file' not in request.files:
            raise ValueError('Please select an FTIR CSV file.')

        uploaded_file = request.files['ftir_file']

        if not uploaded_file.filename:
            raise ValueError('No CSV file was selected.')

        if not uploaded_file.filename.lower().endswith('.csv'):
            raise ValueError('Only CSV files are accepted.')

        filename = secure_filename(uploaded_file.filename)

        if not filename:
            raise ValueError('Invalid filename.')

        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        csv_path = UPLOAD_FOLDER / unique_filename

        uploaded_file.save(str(csv_path))

        # Run FTIR prediction
        results = ftir_detector.predict_csv(csv_path)

        return render_template(
            'ftir_analysis.html',
            results=results,
            error=None
        )

    except ValueError as e:
        return render_template(
            'ftir_analysis.html',
            results=None,
            error=str(e)
        ), 400

    except Exception:
        app.logger.exception('FTIR analysis failed')

        return render_template(
            'ftir_analysis.html',
            results=None,
            error='FTIR analysis failed. Check that your CSV matches the 2522-column template.'
        ), 500

    finally:
        # Delete temporary uploaded CSV
        if csv_path and csv_path.exists():
            csv_path.unlink()


# =====================================================
# IMAGE UPLOAD AND ANALYSIS
# =====================================================

@app.route('/upload', methods=['GET', 'POST'])
def upload():

    if request.method == 'GET':
        return render_template(
            'upload.html',
            food_categories=FOOD_CATEGORIES,
            butter_model_ready=butter_detector.is_trained(),
            butter_experimental_ready=experimental_butter_detector.is_trained(),
            butter_experimental_notice=EXPERIMENTAL_STATUS_TEXT,
            honey_status=honey_detector.get_status(),
            honey_wavelengths=HONEY_WAVELENGTH_COLUMNS
        )

    conn = None
    image_path = None

    try:
        user_id = init_sample_user()
        food_category = request.form.get('food_category')

        if not food_category or food_category not in FOOD_CATEGORIES:
            return jsonify({
                'error': 'Invalid food category'
            }), 400

        honey_result = None
        if food_category == 'honey':
            image_file = request.files.get('image')
            spectral_text = (request.form.get('spectral_text') or '').strip()

            if image_file and image_file.filename:
                raw_name = image_file.filename
                ext = raw_name.rsplit('.', 1)[-1].lower() if '.' in raw_name else ''
                if ext in ALLOWED_EXTENSIONS:
                    return jsonify({
                        'error': (
                            'Honey detection requires calibrated 128-band hyperspectral CSV data '
                            '(399.40nm-1063.79nm), not an ordinary photograph.'
                        )
                    }), 400
                if ext != 'csv':
                    return jsonify({
                        'error': (
                            "Honey spectral upload requires a '.csv' file with 128 wavelength columns "
                            '(399.40nm-1063.79nm).'
                        )
                    }), 400

                filename = secure_filename(raw_name) or 'honey_spectra.csv'
                unique_filename = f"{uuid.uuid4().hex}_{filename}"
                image_path = UPLOAD_FOLDER / unique_filename
                image_file.save(str(image_path))
                honey_result = honey_detector.predict_csv(str(image_path))
            elif spectral_text:
                import pandas as pd
                filename = 'honey_pasted_spectra.csv'
                unique_filename = f"{uuid.uuid4().hex}_{filename}"
                image_path = UPLOAD_FOLDER / unique_filename

                if '399.40nm' in spectral_text:
                    Path(image_path).write_text(spectral_text, encoding='utf-8')
                    honey_result = honey_detector.predict_csv(str(image_path))
                else:
                    lines = [ln.strip() for ln in spectral_text.splitlines() if ln.strip()]
                    rows = []
                    for ln in lines:
                        tokens = [t for t in re.split(r'[\s,;]+', ln) if t]
                        rows.append([float(t) for t in tokens])
                    try:
                        validated = coerce_spectral_input(rows)
                    except ValueError as ve:
                        return jsonify({'error': str(ve)}), 400
                    pd.DataFrame(validated, columns=list(HONEY_WAVELENGTH_COLUMNS)).to_csv(
                        image_path, index=False
                    )
                    honey_result = honey_detector.predict_csv(str(image_path))
            else:
                return jsonify({
                    'error': (
                        'No hyperspectral CSV file or 128-band spectral vector provided for Honey analysis.'
                    )
                }), 400

            if not honey_result.get('success'):
                if image_path and image_path.exists():
                    image_path.unlink(missing_ok=True)
                return jsonify({
                    'error': honey_result.get('error', 'Honey spectral validation failed.')
                }), 400
        else:
            if 'image' not in request.files:
                return jsonify({
                    'error': 'No image file provided'
                }), 400

            image_file = request.files['image']

            if image_file.filename == '':
                return jsonify({
                    'error': 'No image selected'
                }), 400

            if not allowed_file(image_file.filename):
                return jsonify({
                    'error': 'Invalid file type'
                }), 400

            filename = secure_filename(image_file.filename)
            unique_filename = f"{uuid.uuid4().hex}_{filename}"

            image_path = UPLOAD_FOLDER / unique_filename
            image_file.save(str(image_path))

        # Save sample to database
        conn = get_db()
        cursor = conn.cursor()

        cursor.execute(
            '''
            INSERT INTO food_samples
            (user_id, food_category, image_filename, image_path)
            VALUES (?, ?, ?, ?)
            ''',
            (
                user_id,
                food_category,
                filename,
                str(image_path)
            )
        )

        sample_id = cursor.lastrowid
        conn.commit()

        # Machine-learning image detection
        # Turmeric uses the separately trained EfficientNetB0 + SVM V2 model.
        # Other food categories continue using the original detector.
        is_turmeric_v2 = food_category == 'turmeric'

        is_butter_experimental = False
        is_honey_spectral = False
        if is_turmeric_v2:
            from ml.image_detector_v2 import turmeric_detector_v2

            v2_result = turmeric_detector_v2.predict(str(image_path))

            if not v2_result.get('success'):
                raise ValueError(
                    v2_result.get(
                        'error',
                        'Turmeric image analysis could not be completed.'
                    )
                )

            predicted_percentage = int(
                v2_result['adulteration_percentage']
            )

            primary_result = {
                'model_used': 'EfficientNetB0 + SVM V2',
                'prediction': f'{predicted_percentage}%',
                # V2 does not provide calibrated confidence.
                'confidence': None,
                'adulterant_detected': (
                    'wheat_flour' if predicted_percentage > 0 else None
                ),
                'is_adulterated': predicted_percentage > 0,
                'adulteration_percentage': predicted_percentage
            }

            ml_results = {'v2': v2_result}

        elif food_category == 'black_pepper':
            pepper_result = black_pepper_detector.predict(
                str(image_path)
            )

            if not pepper_result.get('success'):
                raise ValueError(
                    pepper_result.get(
                        'error',
                        'Black pepper analysis failed.'
                    )
                )

            primary_result = {
                'model_used': 'Roboflow Black Pepper Detector',
                'prediction': pepper_result['prediction'],
                'confidence': pepper_result.get('confidence'),
                'adulterant_detected': pepper_result.get(
                    'adulterant_detected'
                ),
                'is_adulterated': (
                    True if pepper_result['status'] == 'adulterant_detected'
                    else False if pepper_result['status'] == 'pepper_detected'
                    else None
                ),
                'detection_status': pepper_result['status'],
                'detections': pepper_result.get('detections', {})
            }

            ml_results = {'pepper': pepper_result}

        elif food_category == 'milk':
            milk_result = milk_predict(str(image_path))

            primary_result = {
                'model_used': 'OpenCV Milk Colour Screening',
                'prediction': milk_result.get('status', 'unknown'),
                'confidence': None,
                'visual_screening_score': milk_result.get('confidence'),
                'adulterant_detected': None,
                'is_adulterated': milk_result.get('is_adulterated'),
                'message': milk_result.get('message', ''),
                'features': milk_result.get('features', {})
            }

            ml_results = {'milk': milk_result}

        elif food_category in ('red_chilli', 'cinnamon'):
            new_detector = (chilli_detector if food_category == 'red_chilli'
                            else cinnamon_detector)
            new_result = new_detector.predict(str(image_path))

            if not new_result.get('success'):
                raise ValueError(new_result.get(
                    'error', 'Image analysis could not be completed.'))

            primary_result = {
                'model_used': new_result['model_used'],
                'prediction': new_result['prediction'],
                'confidence': new_result['confidence'],
                'adulterant_detected': new_result['adulterant_detected'],
                'is_adulterated': new_result['is_adulterated'],
                'adulteration_percentage': new_result['adulteration_percentage'],
            }
            ml_results = {'random_forest': new_result}

        elif food_category == 'butter':
            if butter_detector.is_trained():
                butter_result = butter_detector.predict(str(image_path))
                if not butter_result.get('success'):
                    raise ValueError(
                        butter_result.get(
                            'error',
                            'Butter image analysis could not be completed.'
                        )
                    )
                primary_result = {
                    'model_used': butter_result['model_used'],
                    'prediction': butter_result['prediction'],
                    'confidence': butter_result.get('confidence'),
                    'adulterant_detected': butter_result.get('adulterant_detected'),
                    'is_adulterated': butter_result.get('is_adulterated'),
                }
                ml_results = {'butter': butter_result}
            elif experimental_butter_detector.is_trained():
                butter_result = experimental_butter_detector.predict(str(image_path))
                if not butter_result.get('success'):
                    raise ValueError(
                        butter_result.get(
                            'error',
                            'Experimental butter recognition failed.'
                        )
                    )
                is_butter_experimental = True
                matched = butter_result.get('matched_adulterant_material')
                primary_result = {
                    'model_used': butter_result['model_used'],
                    'prediction': butter_result['prediction'],
                    'status': butter_result['status'],
                    'matched_adulterant_material': matched,
                    'confidence': butter_result.get('confidence'),
                    'adulterant_detected': None,
                    'is_adulterated': None,
                    'is_pure_butter': None,
                    'experimental': True,
                    'notice': butter_result.get('notice', EXPERIMENTAL_STATUS_TEXT),
                    'message': butter_result.get('message', ''),
                }
                ml_results = {'butter_experimental': butter_result}
            else:
                butter_result = butter_detector.predict(str(image_path))
                raise ValueError(
                    butter_result.get(
                        'error',
                        'Butter detection model has not been trained yet.'
                    )
                )

        elif food_category == 'honey':
            is_honey_spectral = True
            primary_result = {
                'model_used': honey_result['model_used'],
                'prediction': honey_result['prediction'],
                'status': honey_result['status'],
                'confidence': honey_result.get('confidence'),
                'probabilities': honey_result.get('probabilities'),
                'adulterant_detected': honey_result.get('adulterant_detected'),
                'is_adulterated': honey_result.get('is_adulterated'),
                'concentration_estimate': None,
                'concentration_supported': False,
                'concentration_note': honey_result.get('concentration_note'),
                'ood_check': honey_result.get('ood_check'),
                'spectral_summary': honey_result.get('spectral_summary'),
                'row_count': honey_result.get('row_count', 1),
                'status_counts': honey_result.get('status_counts'),
                'bypass_health_fusion': honey_result.get('bypass_health_fusion', True),
                'disclosure': honey_result.get('disclosure', HONEY_RESEARCH_DISCLOSURE),
                'message': honey_result.get('message', ''),
            }
            ml_results = {'honey_spectral': honey_result}

        else:
            ml_results = detector.predict_all_models(
                food_category,
                str(image_path)
            )

            primary_result = ml_results.get(
                'random_forest',
                ml_results.get('svm', {})
            )

        # Optional chemical test
        chemical_result = None

        chemical_test_type = request.form.get(
            'chemical_test_type'
        )

        chemical_result_value = request.form.get(
            'chemical_result'
        )

        if chemical_test_type and chemical_result_value:

            is_positive = (
                chemical_result_value.lower()
                in ('positive', 'yes', '1', 'true')
            )

            chemical_result = {
                'test_type': chemical_test_type,
                'is_positive': is_positive,
                'result_value': chemical_result_value,
                'confidence': 0.85 if is_positive else 0.15,
                'adulterant_detected': (
                    FOOD_CATEGORIES
                    .get(food_category, {})
                    .get('common_adulterant')
                    if is_positive else None
                )
            }

            cursor.execute(
                '''
                INSERT INTO chemical_tests
                (sample_id, test_type, result_value,
                 is_positive, notes)
                VALUES (?, ?, ?, ?, ?)
                ''',
                (
                    sample_id,
                    chemical_test_type,
                    chemical_result_value,
                    is_positive,
                    'User submitted'
                )
            )

        # Save ML detection
        if primary_result:
            cursor.execute(
                '''
                INSERT INTO ml_detections
                (sample_id, model_used, prediction,
                 confidence, adulterant_detected, is_adulterated)
                VALUES (?, ?, ?, ?, ?, ?)
                ''',
                (
                    sample_id,
                    primary_result.get('model_used', 'unknown'),
                    primary_result.get('prediction', 'unknown'),
                    (
                        primary_result.get('confidence')
                        if primary_result.get('confidence') is not None
                        else 0.0
                    ),
                    primary_result.get('adulterant_detected'),
                    primary_result.get('is_adulterated', False)
                )
            )

        # Multimodal fusion
        # V2 has no calibrated confidence, so it must not be passed into
        # the legacy confidence-weighted fusion logic.
        if is_turmeric_v2:
            fusion_result = {
                'consolidated_assessment': (
                    f'Estimated {predicted_percentage}% wheat-flour adulteration'
                    if predicted_percentage > 0
                    else 'No wheat-flour adulteration detected (0% class)'
                ),
                'possible_adulterant': (
                    'wheat_flour' if predicted_percentage > 0 else None
                ),
                'is_adulterated': predicted_percentage > 0,
                'risk_level': 'unknown',
                'health_impact': None,
                'recommended_action': (
                    'Use laboratory testing to confirm the result. '
                    'This image model only screens for wheat-flour adulteration '
                    'in turmeric powder.'
                ),
                'fusion_method': 'image_v2_classification_no_confidence',
                'image_confidence': None,
                'chemical_confidence': (
                    chemical_result.get('confidence')
                    if chemical_result else None
                ),
                'overall_confidence': None,
                'adulteration_percentage': predicted_percentage,
                'explanation': (
                    'Estimated wheat-flour adulteration percentage from the '
                    'EfficientNetB0 + SVM V2 image classifier. This is a '
                    'screening estimate, not laboratory confirmation.'
                )
            }

        elif food_category == 'black_pepper':
            pepper_status = primary_result.get('detection_status')

            if pepper_status == 'adulterant_detected':
                assessment = (
                    'Papaya seeds detected - preliminary adulteration warning'
                )
                recommended_action = (
                    'Do not treat this screening result as laboratory confirmation. '
                    'Submit the sample for laboratory testing.'
                )

            elif pepper_status == 'pepper_detected':
                assessment = (
                    'Black pepper detected; no papaya seeds detected in this image. '
                    'This does not prove the sample is pure.'
                )
                recommended_action = (
                    'No papaya seeds were recognised in this image. '
                    'Laboratory testing is recommended to confirm purity.'
                )

            else:
                assessment = (
                    'Inconclusive - the model did not recognise black pepper '
                    'or papaya seeds in this image.'
                )
                recommended_action = (
                    'Retake the image with a clear, well-lit close-up. '
                    'Use laboratory testing to confirm the sample.'
                )

            fusion_result = {
                'consolidated_assessment': assessment,
                'possible_adulterant': primary_result.get(
                    'adulterant_detected'
                ),
                'is_adulterated': primary_result.get('is_adulterated'),
                'risk_level': 'unknown',
                'health_impact': None,
                'recommended_action': recommended_action,
                'fusion_method': 'roboflow_black_pepper_object_detection',
                'image_confidence': primary_result.get('confidence'),
                'chemical_confidence': (
                    chemical_result.get('confidence')
                    if chemical_result else None
                ),
                'overall_confidence': None,
                'explanation': (
                    'This image screening model checks for visible papaya seeds '
                    'in black pepper. It does not estimate adulteration percentage '
                    'or prove that a sample is pure. Laboratory confirmation is '
                    'required.'
                )
            }

        elif food_category == 'milk':
            milk_message = primary_result.get('message', '')
            fusion_result = {
                'consolidated_assessment': milk_message,
                'possible_adulterant': None,
                'is_adulterated': primary_result.get('is_adulterated'),
                'risk_level': 'unknown',
                'health_impact': None,
                'recommended_action': (
                    'This is a preliminary colour-based screening result, '
                    'not proof of milk adulteration or purity. Use validated '
                    'chemical tests or an accredited laboratory for confirmation.'
                ),
                'fusion_method': 'opencv_milk_colour_screening',
                'image_confidence': None,
                'chemical_confidence': (
                    chemical_result.get('confidence')
                    if chemical_result else None
                ),
                'overall_confidence': None,
                'explanation': milk_message
            }

        elif is_butter_experimental:
            # Never send experimental adulterant-only predictions into health-risk fusion
            matched = primary_result.get('matched_adulterant_material')
            is_inconclusive = primary_result.get('status') == 'inconclusive' or not matched
            assessment = (
                'Inconclusive — sample could not be matched to known reference adulterant materials'
                if is_inconclusive
                else f"Experimental material similarity: {matched.replace('_', ' ').title()}"
            )
            fusion_result = {
                'consolidated_assessment': assessment,
                'possible_adulterant': None,
                'is_adulterated': None,
                'risk_level': 'unknown',
                'health_impact': None,
                'recommended_action': (
                    'This experimental model only evaluates visual similarity to reference '
                    'adulterant materials and cannot verify butter purity or adulteration. '
                    'Accredited laboratory testing is required.'
                ),
                'fusion_method': 'experimental_adulterant_recognition_no_fusion',
                'image_confidence': primary_result.get('confidence'),
                'chemical_confidence': None,
                'overall_confidence': None,
                'experimental_notice': EXPERIMENTAL_STATUS_TEXT,
                'explanation': primary_result.get('message') or EXPERIMENTAL_STATUS_TEXT,
            }

        elif is_honey_spectral:
            honey_status = primary_result.get('status')
            if honey_status == 'inconclusive':
                # Never route inconclusive or OOD spectral readings into health-risk fusion
                fusion_result = {
                    'consolidated_assessment': (
                        'Inconclusive — spectral reading outside validated honey domain or confidence margin'
                    ),
                    'possible_adulterant': None,
                    'is_adulterated': None,
                    'risk_level': 'unknown',
                    'health_impact': None,
                    'recommended_action': (
                        'Check SOC-710 hyperspectral wavelength calibration (399.40nm-1063.79nm) or '
                        'submit sample to an accredited food-testing laboratory (EA-IRMS, NMR, HPLC).'
                    ),
                    'fusion_method': 'honey_hsi_spectral_inconclusive_no_fusion',
                    'image_confidence': None,
                    'chemical_confidence': None,
                    'overall_confidence': None,
                    'research_disclosure': HONEY_RESEARCH_DISCLOSURE,
                    'explanation': primary_result.get('message') or HONEY_RESEARCH_DISCLOSURE,
                }
            else:
                is_honey_adul = bool(primary_result.get('is_adulterated'))
                assessment = (
                    'Sugar adulteration detected — hyperspectral derivative screening flag'
                    if is_honey_adul
                    else 'Pure-like reference — spectral signature matches pure dataset honey controls'
                )
                fusion_result = {
                    'consolidated_assessment': assessment,
                    'possible_adulterant': 'sugar_syrup' if is_honey_adul else None,
                    'is_adulterated': is_honey_adul,
                    'risk_level': 'unknown',
                    'health_impact': None,
                    'recommended_action': (
                        'Research-model screening prediction only, not laboratory certification. '
                        'Exact % concentration is withheld because cross-variety quantification did not validate reliably. '
                        'Confirm with EA-IRMS, NMR, or HPLC.'
                    ),
                    'fusion_method': 'honey_hsi_spectral_screening',
                    'image_confidence': primary_result.get('confidence'),
                    'chemical_confidence': None,
                    'overall_confidence': None,
                    'research_disclosure': HONEY_RESEARCH_DISCLOSURE,
                    'explanation': primary_result.get('message') or HONEY_RESEARCH_DISCLOSURE,
                }

        else:
            fusion_result = fusion.fuse(
                primary_result,
                chemical_result,
                food_category
            )

        # Save report
        health_impact = fusion_result.get('health_impact')
        health_effects = ''

        if isinstance(health_impact, dict):
            health_effects = health_impact.get(
                'health_effects',
                ''
            )

        cursor.execute(
            '''
            INSERT INTO reports
            (
                sample_id,
                consolidated_assessment,
                possible_adulterant,
                risk_level,
                health_impact,
                recommended_action,
                fusion_method,
                image_confidence,
                chemical_confidence,
                overall_confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            (
                sample_id,
                fusion_result.get('consolidated_assessment', ''),
                fusion_result.get('possible_adulterant'),
                fusion_result.get('risk_level'),
                health_effects,
                fusion_result.get('recommended_action', ''),
                fusion_result.get('fusion_method', ''),
                (
                    fusion_result.get('image_confidence')
                    if fusion_result.get('image_confidence') is not None
                    else 0.0
                ),
                (
                    fusion_result.get('chemical_confidence')
                    if fusion_result.get('chemical_confidence') is not None
                    else 0.0
                ),
                (
                    fusion_result.get('overall_confidence')
                    if fusion_result.get('overall_confidence') is not None
                    else 0.0
                )
            )
        )

        conn.commit()

        # Prepare results
        result_data = {
            'sample_id': sample_id,
            'food_category': food_category,
            'food_name': FOOD_CATEGORIES[food_category]['name'],
            'image_filename': filename,
            'image_path': str(image_path),
            'ml_results': ml_results,
            'primary_result': primary_result,
            'chemical_result': chemical_result,
            'fusion_result': fusion_result,
            'timestamp': DateTime.now().strftime(
                '%Y-%m-%d %H:%M:%S'
            )
        }

        return render_template(
            'results.html',
            **result_data
        )

    except Exception as e:

        if conn:
            conn.rollback()

        app.logger.exception("Food sample analysis failed")

        return jsonify({
            'error': str(e)
        }), 500

    finally:
        if conn:
            conn.close()
            # =====================================================
# VIEW SINGLE RESULT
# =====================================================

@app.route('/results/<int:sample_id>')
def view_result(sample_id):

    conn = get_db()

    try:
        cursor = conn.cursor()

        cursor.execute(
            'SELECT * FROM food_samples WHERE id = ?',
            (sample_id,)
        )

        sample = cursor.fetchone()

        if not sample:
            return redirect(url_for('index'))

        cursor.execute(
            '''
            SELECT * FROM ml_detections
            WHERE sample_id = ?
            ORDER BY detection_timestamp DESC
            LIMIT 1
            ''',
            (sample_id,)
        )

        ml_detection = cursor.fetchone()

        cursor.execute(
            '''
            SELECT * FROM chemical_tests
            WHERE sample_id = ?
            ORDER BY test_timestamp DESC
            LIMIT 1
            ''',
            (sample_id,)
        )

        chemical_test = cursor.fetchone()

        cursor.execute(
            '''
            SELECT * FROM reports
            WHERE sample_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            ''',
            (sample_id,)
        )

        report = cursor.fetchone()

        food_name = FOOD_CATEGORIES.get(
            sample['food_category'], {}
        ).get(
            'name',
            sample['food_category']
        )

        saved_detection = dict(ml_detection) if ml_detection else {}
        saved_report = dict(report) if report else {}

        is_turmeric_v2_saved = (
            sample['food_category'] == 'turmeric'
            and 'V2' in str(saved_detection.get('model_used', ''))
        )

        if is_turmeric_v2_saved:
            prediction_text = str(
                saved_detection.get('prediction', '0%')
            )

            try:
                saved_percentage = int(
                    prediction_text.replace('%', '').strip()
                )
            except ValueError:
                saved_percentage = 0

            saved_detection['adulteration_percentage'] = saved_percentage
            saved_detection['confidence'] = None
            saved_detection['is_adulterated'] = saved_percentage > 0
            saved_detection['adulterant_detected'] = (
                'wheat_flour' if saved_percentage > 0 else None
            )

            saved_report['is_adulterated'] = saved_percentage > 0
            saved_report['adulteration_percentage'] = saved_percentage
            saved_report['image_confidence'] = None
            saved_report['overall_confidence'] = None
            saved_report['health_impact'] = None

            saved_report['explanation'] = (
                'Estimated wheat-flour adulteration percentage from the '
                'EfficientNetB0 + SVM V2 image classifier. This is a '
                'screening estimate, not laboratory confirmation.'
            )

        is_black_pepper_saved = (
            sample['food_category'] == 'black_pepper'
            and 'Roboflow Black Pepper Detector'
            in str(saved_detection.get('model_used', ''))
        )

        if is_black_pepper_saved:
            saved_detection['confidence'] = None

            if saved_detection.get('is_adulterated') is True:
                saved_detection['detection_status'] = 'adulterant_detected'
            elif saved_detection.get('is_adulterated') is False:
                saved_detection['detection_status'] = 'pepper_detected'
            else:
                saved_detection['detection_status'] = 'inconclusive'

            saved_report['image_confidence'] = None
            saved_report['overall_confidence'] = None
            saved_report['chemical_confidence'] = None
            saved_report['risk_level'] = 'unknown'
            saved_report['health_impact'] = None
            saved_report['fusion_method'] = (
                'roboflow_black_pepper_object_detection'
            )

            saved_report['explanation'] = (
                'This image screening model checks for visible papaya '
                'seeds in black pepper. It does not estimate adulteration '
                'percentage or prove that a sample is pure. '
                'Laboratory confirmation is required.'
            )
        is_butter_saved = (
            sample['food_category'] == 'butter'
        )
        is_butter_experimental_saved = (
            is_butter_saved
            and 'experimental' in str(saved_detection.get('model_used', '')).lower()
        )
        if is_butter_experimental_saved:
            saved_detection['is_adulterated'] = None
            saved_detection['adulterant_detected'] = None
            if saved_detection.get('prediction') == 'inconclusive':
                saved_detection['confidence'] = None
            saved_report['is_adulterated'] = None
            saved_report['possible_adulterant'] = None
            saved_report['health_impact'] = None
            saved_report['risk_level'] = 'unknown'
            saved_report['overall_confidence'] = None
            saved_report['fusion_method'] = 'experimental_adulterant_recognition_no_fusion'
            saved_report['experimental_notice'] = EXPERIMENTAL_STATUS_TEXT
            saved_report['explanation'] = EXPERIMENTAL_STATUS_TEXT
        is_honey_saved = (
            sample['food_category'] == 'honey'
        )
        if is_honey_saved:
            is_inc = (
                str(saved_detection.get('prediction', '')).lower() == 'inconclusive'
                or 'inconclusive' in str(saved_report.get('fusion_method', '')).lower()
            )
            saved_detection['status'] = 'inconclusive' if is_inc else (
                'adulteration_detected' if saved_detection.get('is_adulterated') else 'pure_like_reference'
            )
            saved_detection['concentration_supported'] = False
            if is_inc:
                saved_detection['is_adulterated'] = None
                saved_detection['confidence'] = None
                saved_report['is_adulterated'] = None
                saved_report['possible_adulterant'] = None
            saved_report['health_impact'] = None
            saved_report['risk_level'] = 'unknown'
            saved_report['overall_confidence'] = None
            saved_report['research_disclosure'] = HONEY_RESEARCH_DISCLOSURE
            if not saved_report.get('explanation'):
                saved_report['explanation'] = HONEY_RESEARCH_DISCLOSURE
        return render_template(
            'results.html',
            sample_id=sample_id,
            food_category=sample['food_category'],
            food_name=food_name,
            image_filename=sample['image_filename'],
            image_path=sample['image_path'],
            ml_results={
                'v2' if is_turmeric_v2_saved else 'pepper' if is_black_pepper_saved else 'butter' if is_butter_saved else 'honey_spectral' if is_honey_saved else 'random_forest':
                    saved_detection
            },
            primary_result=saved_detection,
            chemical_result=(
                dict(chemical_test)
                if chemical_test else None
            ),
            fusion_result=saved_report,
            timestamp=sample['upload_timestamp']
        )

    finally:
        conn.close()


# =====================================================
# DETECTION HISTORY
# =====================================================

@app.route('/history')
def history():

    conn = get_db()

    try:
        cursor = conn.cursor()

        cursor.execute(
            '''
            SELECT
                fs.id,
                fs.food_category,
                fs.image_filename,
                fs.upload_timestamp,
                r.consolidated_assessment,
                r.possible_adulterant,
                r.risk_level,
                r.overall_confidence
            FROM food_samples fs
            LEFT JOIN reports r
            ON fs.id = r.sample_id
            ORDER BY fs.upload_timestamp DESC
            LIMIT 50
            '''
        )

        records = cursor.fetchall()
        history_data = []

        for record in records:
            history_data.append({
                'id': record['id'],
                'food_category': record['food_category'],
                'food_name': FOOD_CATEGORIES.get(
                    record['food_category'], {}
                ).get(
                    'name',
                    record['food_category']
                ),
                'image_filename': record['image_filename'],
                'upload_timestamp': record['upload_timestamp'],
                'assessment': (
                    record['consolidated_assessment'] or 'Pending'
                ),
                'adulterant': (
                    record['possible_adulterant'] or 'None'
                ),
                'risk_level': (
                    record['risk_level'] or 'Unknown'
                ),
                'confidence': (
                    record['overall_confidence'] or 0.0
                )
            })

        return render_template(
            'history.html',
            history=history_data
        )

    finally:
        conn.close()


# =====================================================
# API PREDICTION
# =====================================================

@app.route('/api/predict', methods=['POST'])
def api_predict():

    try:
        data = request.get_json(silent=True) or {}

        food_category = data.get('food_category')
        image_path = data.get('image_path') or data.get('csv_path')

        if food_category == 'honey':
            spectra_payload = data.get('spectra') if 'spectra' in data else data.get('spectral_values')
            if spectra_payload is not None:
                result = honey_detector.predict_spectra(
                    spectra_payload,
                    wavelengths=data.get('wavelengths'),
                    units=data.get('units', 'nm')
                )
            elif image_path:
                result = honey_detector.predict_csv(image_path)
            else:
                return jsonify({
                    'error': 'Honey prediction requires 128-band spectra array/dict or hyperspectral csv_path.'
                }), 400
            if not result.get('success'):
                return jsonify(result), 400
            return jsonify(result)

        if not food_category or not image_path:
            return jsonify({
                'error': 'Missing required fields'
            }), 400

        if food_category not in FOOD_CATEGORIES:
            return jsonify({
                'error': 'Invalid food category'
            }), 400

        if food_category == 'turmeric':
            from ml.image_detector_v2 import turmeric_detector_v2

            result = turmeric_detector_v2.predict(image_path)

        elif food_category == 'butter':
            if butter_detector.is_trained():
                result = butter_detector.predict(image_path)
            elif experimental_butter_detector.is_trained():
                result = experimental_butter_detector.predict(image_path)
            else:
                result = butter_detector.predict(image_path)

        else:
            result = detector.predict(
                food_category,
                image_path
            )

        return jsonify(result)

    except Exception as e:
        app.logger.exception("API prediction failed")

        return jsonify({
            'error': str(e)
        }), 500


# =====================================================
# HEALTH INFORMATION API
# =====================================================

@app.route('/api/health-info/<adulterant>/<food_category>')
def api_health_info(adulterant, food_category):

    info = kb.assess_health_impact(
        adulterant,
        food_category
    )

    return jsonify(info)


# =====================================================
# FOOD CATEGORIES API
# =====================================================

@app.route('/api/categories')
def api_categories():
    return jsonify(FOOD_CATEGORIES)


@app.route('/api/honey/status')
def api_honey_status():
    return jsonify(honey_detector.get_status())


@app.route('/api/honey/template-csv')
def honey_template_csv():
    template_path = Path(__file__).resolve().parent / 'dataset' / 'honey' / 'metadata' / 'honey_spectral_template.csv'
    if template_path.exists():
        return send_file(
            str(template_path),
            mimetype='text/csv',
            as_attachment=True,
            download_name='honey_spectral_template.csv'
        )
    header_line = ','.join(HONEY_WAVELENGTH_COLUMNS) + '\n'
    return app.response_class(
        header_line,
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=honey_spectral_template.csv'}
    )


@app.route('/api/honey/predict', methods=['POST'])
def api_honey_predict():
    temp_path = None
    try:
        if 'file' in request.files or 'csv_file' in request.files:
            f = request.files.get('file') or request.files.get('csv_file')
            if not f or not f.filename:
                return jsonify({'success': False, 'error': 'No hyperspectral CSV file provided.'}), 400
            raw_name = f.filename
            ext = raw_name.rsplit('.', 1)[-1].lower() if '.' in raw_name else ''
            if ext in ALLOWED_EXTENSIONS:
                return jsonify({
                    'success': False,
                    'error': 'Honey detection requires 128-band hyperspectral CSV data, not an RGB image.'
                }), 400
            filename = secure_filename(raw_name) or 'honey_spectra.csv'
            temp_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}_{filename}"
            f.save(str(temp_path))
            res = honey_detector.predict_csv(temp_path)
            return jsonify(res), (200 if res.get('success') else 400)

        data = request.get_json(silent=True) or {}
        if 'spectra' in data or 'spectral_values' in data:
            payload = data.get('spectra') if 'spectra' in data else data.get('spectral_values')
            res = honey_detector.predict_spectra(
                payload,
                wavelengths=data.get('wavelengths'),
                units=data.get('units', 'nm')
            )
            return jsonify(res), (200 if res.get('success') else 400)
        if 'csv_path' in data:
            res = honey_detector.predict_csv(data['csv_path'])
            return jsonify(res), (200 if res.get('success') else 400)
        return jsonify({
            'success': False,
            'error': 'Provide a 128-band CSV file or JSON spectra array/object (399.40nm-1063.79nm).'
        }), 400
    except Exception as exc:
        app.logger.exception('Honey API prediction failed')
        return jsonify({'success': False, 'error': str(exc)}), 500
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)
    # =====================================================
# DOWNLOAD REPORT
# =====================================================

@app.route('/download-report/<int:sample_id>')
def download_report(sample_id):

    conn = get_db()

    try:
        cursor = conn.cursor()

        cursor.execute(
            '''
            SELECT * FROM reports
            WHERE sample_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            ''',
            (sample_id,)
        )

        report = cursor.fetchone()

        cursor.execute(
            '''
            SELECT * FROM food_samples
            WHERE id = ?
            ''',
            (sample_id,)
        )

        sample = cursor.fetchone()

    finally:
        conn.close()

    if not report or not sample:
        return redirect(url_for('history'))

    report_text = f"""
FOOD ADULTERATION DETECTION REPORT
=====================================

Report ID: {sample_id}

Food Category: {sample['food_category']}

Sample Image: {sample['image_filename']}

Date: {report['created_at']}

DETECTION RESULTS
-----------------

Consolidated Assessment:
{report['consolidated_assessment']}

Possible Adulterant:
{report['possible_adulterant'] or 'Not identified'}

Risk Level:
{report['risk_level']}

Overall Confidence:
{'Not provided by this classifier' if ('no_confidence' in str(report['fusion_method']) or 'honey_hsi_spectral' in str(report['fusion_method']) or 'experimental' in str(report['fusion_method'])) else report['overall_confidence']}

Fusion Method:
{report['fusion_method']}


HEALTH IMPACT ASSESSMENT
-------------------------

Health Effects:
{report['health_impact'] or 'N/A'}

Recommended Action:
{report['recommended_action'] or 'N/A'}


IMAGE / SPECTRAL ANALYSIS
-------------------------

Model Confidence:
{'Not provided by this classifier' if ('no_confidence' in str(report['fusion_method']) or 'inconclusive' in str(report['fusion_method'])) else report['image_confidence']}


CHEMICAL TEST
-------------

Chemical Confidence:
{report['chemical_confidence'] or 'N/A'}


IMPORTANT LIMITATION
--------------------

Image-based machine learning provides preliminary visual
screening. It cannot independently confirm chemical
adulteration. Laboratory testing is required for definitive
confirmation.


=====================================
Generated by AI-Based Multi-Modal Food
Adulteration Detection System
"""

    report_filename = f"report_{sample_id}.txt"
    report_path = REPORTS_FOLDER / report_filename

    with open(report_path, 'w', encoding='utf-8') as file:
        file.write(report_text)

    return send_file(
        str(report_path),
        as_attachment=True,
        download_name=report_filename
    )


# =====================================================
# SYSTEM STATISTICS
# =====================================================

@app.route('/api/stats')
def api_stats():

    conn = get_db()

    try:
        cursor = conn.cursor()

        cursor.execute(
            'SELECT COUNT(*) FROM food_samples'
        )

        total_samples = cursor.fetchone()[0]

        cursor.execute(
            '''
            SELECT COUNT(*)
            FROM reports
            WHERE possible_adulterant IS NOT NULL
            '''
        )

        adulterated_count = cursor.fetchone()[0]

        cursor.execute(
            '''
            SELECT food_category, COUNT(*)
            FROM food_samples
            GROUP BY food_category
            '''
        )

        category_stats = cursor.fetchall()

        return jsonify({
            'total_samples': total_samples,
            'adulterated_detected': adulterated_count,
            'pure_samples': total_samples - adulterated_count,
            'by_category': {
                row[0]: row[1]
                for row in category_stats
            }
        })

    finally:
        conn.close()


# =====================================================
# DART - RAPID FOOD ADULTERATION SCREENING GUIDE
# =====================================================

from dart_data import DART_CATEGORIES, DART_TESTS, DART_SENSORY_TESTS

@app.route('/dart')
def dart_home():
    return render_template(
        'dart_index.html',
        categories=DART_CATEGORIES,
        total_tests=sum(len(c['tests']) for c in DART_CATEGORIES),
        sensory_tests=DART_SENSORY_TESTS
    )

@app.route('/dart/<category_slug>')
def dart_category(category_slug):
    category = next((c for c in DART_CATEGORIES if c['slug'] == category_slug), None)
    if category is None:
        return redirect(url_for('dart_home'))
    tests = [{**DART_TESTS[test_id], 'id': test_id} for test_id in category['tests']]
    return render_template('dart_category.html', category=category, tests=tests)

@app.route('/dart/test/<test_id>')
def dart_test(test_id):
    test_data = DART_TESTS.get(test_id)
    if test_data is None:
        return redirect(url_for('dart_home'))
    test = {**test_data, 'id': test_id}
    category = next(c for c in DART_CATEGORIES if c['slug'] == test['category'])
    return render_template('dart_test.html', test=test, category=category)

@app.route('/dart/sensory')
def dart_sensory():
    return render_template('dart_sensory.html', sensory_tests=DART_SENSORY_TESTS)

# =====================================================

# START APPLICATION
# =====================================================

if __name__ == '__main__':

    print("=" * 60)
    print("AI-Based Multi-Modal Food Adulteration Detection System")
    print("Capstone Project - Lovely Professional University")
    print("=" * 60)

    port = int(os.environ.get('PORT', 5000))
    print(f"Server starting on http://0.0.0.0:{port}")
    print("=" * 60)

    app.run(
        host='0.0.0.0',
        port=port,
        debug=DEBUG
    )






