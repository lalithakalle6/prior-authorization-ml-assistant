import React, { useState, useEffect, useRef } from 'react';
import './PAForm.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';
const WS_BASE_URL = process.env.REACT_APP_WS_URL || 'ws://localhost:8000';

export default function PAForm() {
  const [formData, setFormData] = useState({
    age: 45,
    gender: 'M',
    insurance_type: 'PPO',
    insurance_company: 'Blue Cross',
    primary_diagnosis_code: 'M54.5',
    procedure_code: 72148,
    procedure_cost: 2500,
    symptom_duration_weeks: 4,
    severity_score: 5,
    prior_conservative_treatment: false,
    weeks_of_conservative_treatment: 0,
    prior_imaging: false,
    clinical_notes_length: 100,
    has_objective_findings: false,
    has_red_flags: false,
    documentation_completeness_score: 0.5,
    provider_specialty: 'Primary Care',
    provider_in_network: true,
  });

  const [prediction, setPrediction] = useState(null);
  const [recommendations, setRecommendations] = useState([]);
  const [validValues, setValidValues] = useState(null);
  const wsRef = useRef(null);

  useEffect(() => {
    fetch(`${API_BASE_URL}/valid-values`)
      .then(res => res.json())
      .then(data => setValidValues(data))
      .catch(err => console.error('Error fetching valid values:', err));
  }, []);

  useEffect(() => {
    const connectWebSocket = () => {
      wsRef.current = new WebSocket(`${WS_BASE_URL}/predict-stream`);

      wsRef.current.onopen = () => {
        console.log('✓ WebSocket connected');
      };

      wsRef.current.onmessage = (event) => {
        const result = JSON.parse(event.data);

        if (result.error) {
          console.error('API Error:', result.error);
          return;
        }

        setPrediction({
          outcome: result.prediction,
          probability: result.approval_probability,
          confidence: result.confidence
        });
        setRecommendations(result.recommendations || []);
      };

      wsRef.current.onerror = (error) => {
        console.error('WebSocket error:', error);
      };

      wsRef.current.onclose = () => {
        console.log('WebSocket closed');
      };
    };

    connectWebSocket();

    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  const handleChange = (e) => {
    const { name, value, type, checked } = e.target;
    
    const newFormData = {
      ...formData,
      [name]: type === 'checkbox' ? checked : (type === 'number' ? (value === '' ? '' : Number(value)) : value)
    };

    setFormData(newFormData);

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(newFormData));
    }
  };

  if (!validValues) {
    return <div className="container">Loading form...</div>;
  }

  return (
    <div className="container">
      <div className="form-section">
        <h1>Prior Authorization Predictor</h1>
        <form>
          <div className="form-group">
            <label>Age</label>
            <input type="number" name="age" value={formData.age} onChange={handleChange} />
          </div>

          <div className="form-group">
            <label>Gender</label>
            <select name="gender" value={formData.gender} onChange={handleChange}>
              {validValues.genders.map(g => <option key={g} value={g}>{g}</option>)}
            </select>
          </div>

          <div className="form-group">
            <label>Insurance Type</label>
            <select name="insurance_type" value={formData.insurance_type} onChange={handleChange}>
              {validValues.insurance_types.map(t => <option key={t} value={t}>{t}</option>)}
            </select>
          </div>

          <div className="form-group">
            <label>Insurance Company</label>
            <select name="insurance_company" value={formData.insurance_company} onChange={handleChange}>
              {validValues.insurance_companies.map(c => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>

          <div className="form-group">
            <label>Primary Diagnosis Code</label>
            <select name="primary_diagnosis_code" value={formData.primary_diagnosis_code} onChange={handleChange}>
              {validValues.primary_diagnosis_codes.map(d => <option key={d} value={d}>{d}</option>)}
            </select>
          </div>

          <div className="form-group">
            <label>Procedure Code</label>
            <select name="procedure_code" value={formData.procedure_code} onChange={handleChange}>
              {validValues.procedure_codes.map(p => <option key={p} value={p}>{p}</option>)}
            </select>
          </div>

          <div className="form-group">
            <label>Procedure Cost</label>
            <input type="number" name="procedure_cost" value={formData.procedure_cost} onChange={handleChange} />
          </div>

          <div className="form-group">
            <label>Symptom Duration (weeks)</label>
            <input type="number" name="symptom_duration_weeks" value={formData.symptom_duration_weeks} onChange={handleChange} />
          </div>

          <div className="form-group">
            <label>Severity Score (1-10)</label>
            <input type="number" name="severity_score" min="1" max="10" value={formData.severity_score} onChange={handleChange} />
          </div>

          <div className="form-group">
            <label>
              <input type="checkbox" name="prior_conservative_treatment" checked={formData.prior_conservative_treatment} onChange={handleChange} />
              Prior Conservative Treatment
            </label>
          </div>

          <div className="form-group">
            <label>Weeks of Conservative Treatment</label>
            <input type="number" name="weeks_of_conservative_treatment" value={formData.weeks_of_conservative_treatment} onChange={handleChange} />
          </div>

          <div className="form-group">
            <label>
              <input type="checkbox" name="prior_imaging" checked={formData.prior_imaging} onChange={handleChange} />
              Prior Imaging
            </label>
          </div>

          <div className="form-group">
            <label>Clinical Notes Length (chars)</label>
            <input type="number" name="clinical_notes_length" value={formData.clinical_notes_length} onChange={handleChange} />
          </div>

          <div className="form-group">
            <label>
              <input type="checkbox" name="has_objective_findings" checked={formData.has_objective_findings} onChange={handleChange} />
              Has Objective Findings
            </label>
          </div>

          <div className="form-group">
            <label>
              <input type="checkbox" name="has_red_flags" checked={formData.has_red_flags} onChange={handleChange} />
              Has Red Flags
            </label>
          </div>

          <div className="form-group">
            <label>Documentation Completeness (0-1)</label>
            <input type="number" name="documentation_completeness_score" min="0" max="1" step="0.1" value={formData.documentation_completeness_score} onChange={handleChange} />
          </div>

          <div className="form-group">
            <label>Provider Specialty</label>
            <select name="provider_specialty" value={formData.provider_specialty} onChange={handleChange}>
              {validValues.provider_specialties.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>

          <div className="form-group">
            <label>
              <input type="checkbox" name="provider_in_network" checked={formData.provider_in_network} onChange={handleChange} />
              Provider In Network
            </label>
          </div>
        </form>
      </div>

      <div className="prediction-section">
        {prediction ? (
          <>
            <h2>PA Prediction</h2>
            
            <div className={`prediction-card ${prediction.outcome}`}>
              <div className="prediction-outcome">
                {prediction.outcome.toUpperCase()}
              </div>
              <div className="prediction-probability">
                {(prediction.probability * 100).toFixed(1)}% Approval Odds
              </div>
              <div className="prediction-confidence">
                Confidence: {prediction.confidence}
              </div>
            </div>

            {recommendations.length > 0 && (
              <div className="recommendations">
                <h3>Recommendations to Improve Approval</h3>
                {recommendations.map((rec, idx) => (
                  <div key={idx} className={`recommendation ${rec.priority}`}>
                    <div className="rec-priority">{rec.priority.toUpperCase()}</div>
                    <div className="rec-issue">{rec.issue}</div>
                    <div className="rec-action">{rec.action}</div>
                    <div className="rec-impact">{rec.impact}</div>
                  </div>
                ))}
              </div>
            )}
          </>
        ) : (
          <div className="prediction-section">Loading predictions...</div>
        )}
      </div>
    </div>
  );
}