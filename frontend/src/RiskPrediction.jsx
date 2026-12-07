
import { useState } from 'react'
import { predictRisk } from './api'
import { BrainCircuit, LoaderCircle, AlertTriangle } from 'lucide-react'

const initialForm = {
  state: 'Punjab',
  district: 'District-01',
  project_type: 'Highway',
  administrative_stage: 'Planning',
  area_acres: 100,
  affected_villages: 3,
  objections: 10,
  litigation_cases: 2,
  compensation_amount_lakh: 500,
  procedural_delay_days: 30,
}

const numericFields = [
  'area_acres',
  'affected_villages',
  'objections',
  'litigation_cases',
  'compensation_amount_lakh',
  'procedural_delay_days',
]

const projectTypes = [
  'Expressway',
  'Highway',
  'Industrial Corridor',
  'Railway',
  'Road Expansion',
]

function RiskPrediction() {
  const [form, setForm] = useState(initialForm)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleChange = (e) => {
    const { name, value } = e.target

    setForm((prev) => ({
      ...prev,
      [name]: numericFields.includes(name) ? Number(value) : value,
    }))
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const res = await predictRisk(form)
      setResult(res.data)
    } catch (err) {
      setError(
        err.response?.data?.error ||
        'Prediction failed. Please check your backend connection and try again.'
      )
    } finally {
      setLoading(false)
    }
  }

  const risk =
    result?.risk_level ||
    result?.predicted_risk ||
    result?.risk

  const delay =
    result?.predicted_delay_days ??
    result?.estimated_delay_days ??
    result?.delay_days

  const probabilities =
    result?.probabilities ||
    result?.risk_probabilities

  const riskColor =
    risk === 'High'
      ? 'text-red-600 bg-red-50 border-red-200'
      : risk === 'Medium'
      ? 'text-amber-600 bg-amber-50 border-amber-200'
      : risk === 'Low'
      ? 'text-green-600 bg-green-50 border-green-200'
      : 'text-slate-600 bg-slate-50 border-slate-200'

  const formatProbability = (value) => {
    const number = Number(value)
    if (!Number.isFinite(number)) return 0

    return Math.max(0, Math.min(number <= 1 ? number * 100 : number, 100))
  }

  const fields = [
    { label: 'State', name: 'state', type: 'text' },
    { label: 'District', name: 'district', type: 'text' },
    {
      label: 'Project Type',
      name: 'project_type',
      type: 'select',
      options: projectTypes,
    },
    {
      label: 'Administrative Stage',
      name: 'administrative_stage',
      type: 'text',
    },
    { label: 'Area (Acres)', name: 'area_acres', type: 'number' },
    { label: 'Affected Villages', name: 'affected_villages', type: 'number' },
    { label: 'Objections', name: 'objections', type: 'number' },
    { label: 'Litigation Cases', name: 'litigation_cases', type: 'number' },
    {
      label: 'Compensation (Lakh)',
      name: 'compensation_amount_lakh',
      type: 'number',
    },
    {
      label: 'Procedural Delay (Days)',
      name: 'procedural_delay_days',
      type: 'number',
    },
  ]

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-800">
          Land Acquisition Risk Prediction
        </h1>
        <p className="text-sm text-slate-500 mt-2">
          Enter project details to estimate acquisition risk and delay.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="bg-white border border-slate-200 rounded-2xl p-6"
      >
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {fields.map((field) => (
            <div key={field.name}>
              <label className="block text-sm font-medium text-slate-700 mb-2">
                {field.label}
              </label>

              {field.type === 'select' ? (
                <select
                  name={field.name}
                  value={form[field.name]}
                  onChange={handleChange}
                  required
                  className="w-full border border-slate-300 rounded-xl px-4 py-3 outline-none focus:ring-2 focus:ring-blue-500"
                >
                  {field.options.map((option) => (
                    <option key={option} value={option}>
                      {option}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  name={field.name}
                  type={field.type}
                  min={field.type === 'number' ? 0 : undefined}
                  step={field.type === 'number' ? 'any' : undefined}
                  value={form[field.name]}
                  onChange={handleChange}
                  placeholder={
                    field.name === 'administrative_stage'
                      ? 'Enter the stage used in your dataset'
                      : ''
                  }
                  required
                  className="w-full border border-slate-300 rounded-xl px-4 py-3 outline-none focus:ring-2 focus:ring-blue-500"
                />
              )}
            </div>
          ))}
        </div>

        <button
          type="submit"
          disabled={loading}
          className="mt-6 w-full flex items-center justify-center gap-2 bg-blue-600 text-white py-3 rounded-xl font-medium hover:bg-blue-700 disabled:opacity-60"
        >
          {loading ? (
            <>
              <LoaderCircle className="animate-spin" size={20} />
              Predicting...
            </>
          ) : (
            <>
              <BrainCircuit size={20} />
              Predict Project Risk
            </>
          )}
        </button>
      </form>

      {error && (
        <div className="bg-red-50 text-red-700 border border-red-200 p-4 rounded-xl">
          {error}
        </div>
      )}

      {result && (
        <div className="bg-white border border-slate-200 rounded-2xl p-6 space-y-5">
          <h2 className="text-xl font-bold text-slate-800">
            Prediction Results
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            <div className={`border rounded-2xl p-6 ${riskColor}`}>
              <p className="text-sm font-medium">Risk Classification</p>
              <h3 className="text-3xl font-bold mt-3">
                {risk ?? 'Unavailable'}
              </h3>
            </div>

            <div className="bg-blue-50 border border-blue-200 text-blue-700 rounded-2xl p-6">
              <p className="text-sm font-medium">Estimated Delay</p>
              <h3 className="text-3xl font-bold mt-3">
                {delay !== undefined && delay !== null
                  ? `${Math.round(Number(delay))} Days`
                  : 'Unavailable'}
              </h3>
            </div>
          </div>

          {probabilities && (
            <div>
              <h3 className="font-semibold mb-3">Risk Probabilities</h3>

              <div className="space-y-3">
                {Object.entries(probabilities).map(([level, value]) => {
                  const percentage = formatProbability(value)

                  return (
                    <div key={level}>
                      <div className="flex justify-between text-sm mb-1">
                        <span>{level}</span>
                        <span>{percentage.toFixed(1)}%</span>
                      </div>

                      <div className="bg-slate-100 h-3 rounded-full overflow-hidden">
                        <div
                          className="bg-blue-600 h-full rounded-full transition-all"
                          style={{ width: `${percentage}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          <div className="flex gap-3 items-start bg-amber-50 border border-amber-200 rounded-xl p-4 text-amber-800 text-sm">
            <AlertTriangle size={20} className="shrink-0" />
            <p>
              Predictions are based on synthetic data and have not been
              validated against real government land acquisition records.
              Results should be treated as estimates.
            </p>
          </div>
        </div>
      )}
    </div>
  )
}

export default RiskPrediction
