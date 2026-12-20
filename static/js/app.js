/**
 * FILE: static/app.js
 * PURPOSE: All the browser-side logic — collecting form data, calling the
 *          Flask API, and rendering the prediction result.
 *
 * THINK OF IT AS: The messenger between the doctor and the model.
 *   1. Doctor fills form and clicks the button
 *   2. This file collects all field values
 *   3. Sends them to Flask (/predict) via fetch()
 *   4. Gets back the prediction result (JSON)
 *   5. Animates and displays it in the right panel
 *
 * NO LIBRARIES NEEDED — this is plain JavaScript (ES6).
 * It runs entirely inside the browser — no install required.
 */


// =============================================================================
// CONFIGURATION
// =============================================================================

// The API URL — automatically uses the same host the page is served from.
// On your laptop: http://localhost:5000/predict
// On network:     http://192.168.x.x:5000/predict
const API_URL = window.location.origin + '/predict';


// =============================================================================
// STEP 1 — COLLECT ALL FORM VALUES
// =============================================================================

/**
 * Reads every input field and returns a plain object with all values.
 * Returns null for number fields left blank (so the model can impute them).
 */
function getFormData() {

  // Helper: read a number input — returns null if blank
  function num(id) {
    const val = document.getElementById(id).value.trim();
    return val === '' ? null : val;
  }

  // Helper: read a radio button group — returns '0' or '1'
  function radio(name) {
    const checked = document.querySelector(`input[name="${name}"]:checked`);
    return checked ? checked.value : '0';
  }

  return {
    patient_name:   document.getElementById('patient_name').value.trim(),
    age:            num('age'),
    pregnancies:    num('pregnancies'),
    prev_gestations:num('prev_gestations'),
    bmi:            num('bmi'),
    hdl:            num('hdl'),
    hemoglobin:     num('hemoglobin'),
    ogtt:           num('ogtt'),
    sys_bp:         num('sys_bp'),
    dia_bp:         num('dia_bp'),
    family_history: radio('family_history'),
    pcos:           radio('pcos'),
    prediabetes:    radio('prediabetes'),
    sedentary:      radio('sedentary'),
    prenatal_loss:  radio('prenatal_loss'),
    large_child:    radio('large_child'),
  };
}


// =============================================================================
// STEP 2 — VALIDATE REQUIRED FIELDS
// =============================================================================

/**
 * Checks that required fields are not empty.
 * Returns an error message string, or null if everything is OK.
 */
function validateForm(data) {
  const required = [
    { key: 'age',            label: 'Age' },
    { key: 'pregnancies',    label: 'No. of pregnancies' },
    { key: 'prev_gestations',label: 'Previous gestational complications' },
    { key: 'bmi',            label: 'BMI' },
    { key: 'hemoglobin',     label: 'Hemoglobin' },
    { key: 'dia_bp',         label: 'Diastolic BP' },
  ];

  for (const field of required) {
    if (data[field.key] === null || data[field.key] === '') {
      return `Please enter a value for: ${field.label}`;
    }
  }

  // Basic range checks for common typos
  if (parseFloat(data.bmi) < 10 || parseFloat(data.bmi) > 70) {
    return 'BMI looks unusual. Please check the value (normal range: 14–60).';
  }
  if (parseFloat(data.age) < 10 || parseFloat(data.age) > 65) {
    return 'Age looks unusual. Please check the value.';
  }

  return null;  // All good
}


// =============================================================================
// STEP 3 — MAIN PREDICTION FUNCTION
// Called when the doctor clicks "Calculate GDM Risk"
// =============================================================================

async function runPrediction() {
  const btn       = document.getElementById('predictBtn');
  const btnText   = document.getElementById('btnText');
  const spinner   = document.getElementById('btnSpinner');
  const errorEl   = document.getElementById('errorBanner');

  // Hide any previous error
  errorEl.style.display = 'none';

  // Collect form data
  const data = getFormData();

  // Validate
  const validationError = validateForm(data);
  if (validationError) {
    errorEl.textContent = validationError;
    errorEl.style.display = 'block';
    return;
  }

  // Set button to loading state
  btn.disabled = true;
  btnText.textContent = 'Analysing ...';
  spinner.style.display = 'inline';

  try {
    // Send to Flask — fetch() is the browser's built-in HTTP client
    const response = await fetch(API_URL, {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(data),
    });

    // Check for HTTP errors (server crashes, 404, etc.)
    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.error || `Server error: ${response.status}`);
    }

    // Parse the JSON result
    const result = await response.json();

    if (result.error) {
      throw new Error(result.error);
    }

    // Display the result
    renderResult(result);

  } catch (err) {
    // Show the error to the doctor
    errorEl.textContent = `Prediction failed: ${err.message}. ` +
      `Make sure the Flask server is running (python app.py).`;
    errorEl.style.display = 'block';

  } finally {
    // Always restore the button, even if something went wrong
    btn.disabled = false;
    btnText.textContent = 'Calculate GDM Risk';
    spinner.style.display = 'none';
  }
}


// =============================================================================
// STEP 4 — RENDER THE RESULT IN THE RIGHT PANEL
// =============================================================================

/**
 * Takes the prediction result object from Flask and updates the UI.
 * Each section of the result panel is updated separately.
 */
function renderResult(result) {

  // Switch from "waiting" state to "result" state
  document.getElementById('waitingState').style.display = 'none';
  document.getElementById('resultState').style.display  = 'block';

  const pct   = result.probability;    // e.g. 67.3
  const level = result.risk_level;     // 'low', 'moderate', or 'high'

  // ---- Timestamp ----
  const now = new Date();
  document.getElementById('resultTime').textContent =
    now.toLocaleTimeString('en-PK', { hour: '2-digit', minute: '2-digit' });

  // ---- Risk badge ----
  const badge = document.getElementById('riskBadge');
  badge.className = 'risk-badge ' + level;
  badge.textContent = result.risk_label;

  // ---- Probability number (animated count-up) ----
  animateNumber('probNumber', pct);

  // ---- Progress bar ----
  const fill = document.getElementById('probFill');
  fill.className = 'prob-fill ' + level;
  // Small delay so the CSS transition actually animates
  setTimeout(() => { fill.style.width = Math.min(pct, 100) + '%'; }, 60);

  // ---- Clinical advice ----
  const adviceBox = document.getElementById('adviceBox');
  adviceBox.className = 'advice-box ' + level;
  adviceBox.textContent = result.risk_advice;

  // ---- Model consensus bars ----
  const modelRows = document.getElementById('modelRows');
  modelRows.innerHTML = '';

  for (const [modelName, modelPct] of Object.entries(result.components)) {
    const row = document.createElement('div');
    row.className = 'model-row';
    row.innerHTML = `
      <span class="model-name">${modelName}</span>
      <div class="model-track">
        <div class="model-bar" style="width: 0%" data-target="${modelPct}"></div>
      </div>
      <span class="model-pct">${modelPct.toFixed(1)}%</span>
    `;
    modelRows.appendChild(row);
  }

  // Animate model bars after a short delay
  setTimeout(() => {
    document.querySelectorAll('.model-bar').forEach(bar => {
      bar.style.width = bar.dataset.target + '%';
    });
  }, 120);

  // ---- Risk flags ----
  const flagConfig = [
    { key: 'bmi_risk',       label: 'BMI ≥ 23 (South Asian)' },
    { key: 'ogtt_risk',      label: 'OGTT ≥ 140 mg/dL' },
    { key: 'bp_risk',        label: 'High blood pressure' },
    { key: 'pcos',           label: 'PCOS' },
    { key: 'prediabetes',    label: 'Prediabetes' },
    { key: 'family_history', label: 'Family history' },
  ];

  const flagsGrid = document.getElementById('flagsGrid');
  flagsGrid.innerHTML = '';

  for (const flag of flagConfig) {
    const isActive = result.risk_flags[flag.key];
    const chip = document.createElement('div');
    chip.className = 'flag-chip ' + (isActive ? 'active' : 'inactive');
    chip.innerHTML = `<div class="flag-dot"></div><span>${flag.label}</span>`;
    flagsGrid.appendChild(chip);
  }

  // ---- Scroll result into view on mobile ----
  if (window.innerWidth < 900) {
    document.getElementById('resultCard').scrollIntoView({
      behavior: 'smooth',
      block: 'start'
    });
  }
}


// =============================================================================
// HELPER: NUMBER COUNT-UP ANIMATION
// =============================================================================

/**
 * Animates a number from its current displayed value to a target value.
 * Makes the probability feel dynamic rather than just appearing.
 *
 * @param {string} elementId - the ID of the element to update
 * @param {number} target    - the final number to display
 */
function animateNumber(elementId, target) {
  const el       = document.getElementById(elementId);
  const duration = 750;   // milliseconds
  const startTime = performance.now();

  // Start from whatever number is currently displayed (or 0)
  const from = parseFloat(el.textContent.replace('%', '')) || 0;

  function step(currentTime) {
    const elapsed  = currentTime - startTime;
    const progress = Math.min(elapsed / duration, 1);

    // Ease-in-out curve: slow start, fast middle, slow end
    const ease = progress < 0.5
      ? 2 * progress * progress
      : -1 + (4 - 2 * progress) * progress;

    const current = from + (target - from) * ease;
    el.textContent = current.toFixed(1);

    if (progress < 1) {
      requestAnimationFrame(step);
    } else {
      el.textContent = target.toFixed(1);  // Snap to exact final value
    }
  }

  requestAnimationFrame(step);
}


// =============================================================================
// CLEAR FORM
// =============================================================================

/**
 * Resets all form fields and shows the waiting state in the result panel.
 * Called when the doctor clicks "Assess new patient" or "Clear all fields".
 */
function clearForm() {
  // Clear all number and text inputs
  document.querySelectorAll('input[type="number"], input[type="text"]').forEach(el => {
    el.value = '';
  });

  // Reset all radio buttons to "No" (value="0")
  document.querySelectorAll('input[type="radio"]').forEach(el => {
    el.checked = el.value === '0';
  });

  // Reset result panel to waiting state
  document.getElementById('waitingState').style.display = 'block';
  document.getElementById('resultState').style.display  = 'none';
  document.getElementById('errorBanner').style.display  = 'none';

  // Reset the probability bar width to 0 for next animation
  const fill = document.getElementById('probFill');
  if (fill) fill.style.width = '0%';

  // Scroll back to top of form
  window.scrollTo({ top: 0, behavior: 'smooth' });
}


// =============================================================================
// KEYBOARD SHORTCUT: Enter key submits the form
// =============================================================================

document.addEventListener('keydown', (e) => {
  // Only trigger if Enter is pressed AND the button is not disabled
  if (e.key === 'Enter' && !document.getElementById('predictBtn').disabled) {
    // Don't trigger if focus is on a textarea (though we don't have one)
    if (document.activeElement.tagName !== 'TEXTAREA') {
      runPrediction();
    }
  }
});
