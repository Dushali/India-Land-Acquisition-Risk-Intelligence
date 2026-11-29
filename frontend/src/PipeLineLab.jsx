import { useEffect, useState } from 'react'
import API from './api'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend
} from 'recharts'
import {
  Workflow, Database, BrainCircuit, CheckCircle2,
  TrendingUp, RefreshCw, Layers3, Target, Activity,
  AlertTriangle
} from 'lucide-react'

const panel = 'bg-white border border-slate-200 rounded-2xl p-5 shadow-sm'
const heading = 'text-lg font-semibold text-slate-800'
const sub = 'text-sm text-slate-500 mt-1'

function MetricCard({ title, value, icon: Icon, color }) {
  return (
    <div className={panel}>
      <div className="flex justify-between items-start">
        <div>
          <p className="text-sm text-slate-500">{title}</p>
          <h2 className="text-2xl font-bold text-slate-800 mt-2">{value}</h2>
        </div>
        <div className={`p-3 rounded-xl ${color}`}>
          <Icon size={20} />
        </div>
      </div>
    </div>
  )
}

function ConfusionMatrix({ matrix, labels, title }) {
  if (!matrix || !labels) return null

  const max = Math.max(...matrix.flat(), 1)

  return (
    <div className={panel}>
      <h3 className={heading}>{title}</h3>
      <p className={sub}>Rows = Actual · Columns = Predicted</p>

      <div className="overflow-x-auto mt-5">
        <table className="w-full text-center border-collapse">
          <thead>
            <tr>
              <th className="p-3 text-xs text-slate-500">Actual / Predicted</th>
              {labels.map(label => (
                <th key={label} className="p-3 text-sm font-semibold text-slate-700">
                  {label}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <th className="p-3 font-semibold text-slate-700">{labels[i]}</th>
                {row.map((value, j) => {
                  const intensity = value / max

                  return (
                    <td
                      key={j}
                      className="p-3 border border-white text-slate-800 font-semibold"
                      style={{
                        backgroundColor: `rgba(59, 130, 246, ${0.12 + intensity * 0.65})`
                      }}
                    >
                      {value}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="text-xs text-slate-400 mt-3">
        Darker cells represent higher prediction counts.
      </p>
    </div>
  )
}

export default function PipelineLab() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selectedModel, setSelectedModel] = useState(0)

  const fetchData = async () => {
    setLoading(true)
    setError('')

    try {
      const response = await API.get('/pipeline-lab')
      setData(response.data)
    } catch (err) {
      console.error(err)
      setError('Unable to load pipeline evaluation. Ensure the Flask backend is running.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchData()
  }, [])

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center py-24">
        <RefreshCw className="animate-spin text-blue-500 mb-4" size={32} />
        <p className="text-slate-500">Executing machine learning pipeline...</p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="bg-red-50 border border-red-200 rounded-2xl p-6">
        <div className="flex items-center gap-3 text-red-600">
          <AlertTriangle size={22} />
          <h2 className="font-semibold">Pipeline Error</h2>
        </div>
        <p className="text-red-600 mt-3">{error}</p>
        <button
          onClick={fetchData}
          className="mt-4 bg-red-600 text-white px-4 py-2 rounded-xl"
        >
          Retry
        </button>
      </div>
    )
  }

  if (!data || !data.results?.length) {
    return <p className="text-slate-500">No pipeline results available.</p>
  }

  const results = data.results
  const current = results[selectedModel] || results[0]

  const metricData = results.map(r => ({
    model: r.model,
    Accuracy: +(r.accuracy * 100).toFixed(2),
    Precision: +(r.precision * 100).toFixed(2),
    Recall: +(r.recall * 100).toFixed(2),
    F1: +(r.f1 * 100).toFixed(2)
  }))

  const classLabels = data.class_labels || ['Low', 'Medium', 'High']
  const report = current.classification_report || {}

  const classReport = classLabels.map(label => ({
    name: label,
    Precision: +( (report[label]?.precision || 0) * 100).toFixed(2),
    Recall: +( (report[label]?.recall || 0) * 100).toFixed(2),
    F1: +( (report[label]?.['f1-score'] || 0) * 100).toFixed(2),
    Support: report[label]?.support || 0
  }))

  const bestModel = results.reduce((best, item) =>
    item.accuracy > best.accuracy ? item : best
  )

  const steps = data.pipeline_steps || [
    'Train-Test Split',
    'Missing Value Imputation',
    'Feature Scaling',
    'Categorical Encoding',
    'Model Training',
    'Evaluation'
  ]

  return (
    <div className="space-y-6">

      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <Workflow className="text-blue-600" size={25} />
            <h1 className="text-2xl font-bold text-slate-800">
              Pipeline Completion Lab
            </h1>
          </div>
          <p className="text-slate-500 mt-2">
            End-to-end machine learning pipeline execution, preprocessing and model evaluation.
          </p>
        </div>

        <button
          onClick={fetchData}
          className="flex items-center gap-2 bg-blue-600 hover:bg-blue-700 text-white px-4 py-2.5 rounded-xl transition"
        >
          <RefreshCw size={16} />
          Run Pipeline
        </button>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <MetricCard
          title="Dataset Records"
          value={data.dataset_size?.toLocaleString() ?? 'N/A'}
          icon={Database}
          color="bg-blue-100 text-blue-600"
        />

        <MetricCard
          title="Training Records"
          value={data.train_size?.toLocaleString() ?? 'N/A'}
          icon={Layers3}
          color="bg-indigo-100 text-indigo-600"
        />

        <MetricCard
          title="Test Records"
          value={data.test_size?.toLocaleString() ?? 'N/A'}
          icon={Target}
          color="bg-emerald-100 text-emerald-600"
        />

        <MetricCard
          title="Best Test Accuracy"
          value={`${(bestModel.accuracy * 100).toFixed(2)}%`}
          icon={TrendingUp}
          color="bg-amber-100 text-amber-600"
        />
      </div>

      {/* Pipeline Workflow */}
      <div className={panel}>
        <div className="flex items-center gap-2">
          <Workflow className="text-blue-600" size={22} />
          <h2 className={heading}>End-to-End Pipeline Workflow</h2>
        </div>

        <p className={sub}>
          Sequential stages of data preparation, training and evaluation.
        </p>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 mt-6">
          {steps.map((step, i) => (
            <div
              key={step}
              className="relative border border-slate-200 bg-slate-50 rounded-xl p-4"
            >
              <div className="flex items-center gap-3">
                <div className="flex items-center justify-center w-9 h-9 rounded-full bg-blue-100 text-blue-700 font-bold">
                  {i + 1}
                </div>

                <div>
                  <p className="font-semibold text-slate-800">{step}</p>
                  <div className="flex items-center gap-1 text-emerald-600 text-xs mt-1">
                    <CheckCircle2 size={13} />
                    Completed
                  </div>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Dataset & Split */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">

        <div className={panel}>
          <h2 className={heading}>Dataset Information</h2>
          <p className={sub}>Features used by the pipeline</p>

          <div className="mt-5">
            <p className="text-sm font-semibold text-slate-700 mb-3">
              Numerical Features ({data.numerical_features?.length || 0})
            </p>

            <div className="flex flex-wrap gap-2">
              {data.numerical_features?.map(feature => (
                <span
                  key={feature}
                  className="bg-blue-50 text-blue-700 border border-blue-100 px-3 py-1.5 rounded-lg text-xs"
                >
                  {feature.replaceAll('_', ' ')}
                </span>
              ))}
            </div>

            <p className="text-sm font-semibold text-slate-700 mt-5 mb-3">
              Categorical Features ({data.categorical_features?.length || 0})
            </p>

            <div className="flex flex-wrap gap-2">
              {data.categorical_features?.map(feature => (
                <span
                  key={feature}
                  className="bg-purple-50 text-purple-700 border border-purple-100 px-3 py-1.5 rounded-lg text-xs"
                >
                  {feature.replaceAll('_', ' ')}
                </span>
              ))}
            </div>
          </div>
        </div>

        <div className={panel}>
          <h2 className={heading}>Train-Test Split</h2>
          <p className={sub}>Dataset partitioning</p>

          <div className="mt-5 space-y-4">
            <div>
              <div className="flex justify-between text-sm mb-2">
                <span className="text-slate-600">Training Set</span>
                <span className="font-semibold text-blue-600">
                  {data.train_size} records
                </span>
              </div>
              <div className="h-3 rounded-full bg-slate-100 overflow-hidden">
                <div
                  className="h-full bg-blue-500 rounded-full"
                  style={{
                    width: `${(data.train_size / data.dataset_size) * 100}%`
                  }}
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-sm mb-2">
                <span className="text-slate-600">Testing Set</span>
                <span className="font-semibold text-emerald-600">
                  {data.test_size} records
                </span>
              </div>
              <div className="h-3 rounded-full bg-slate-100 overflow-hidden">
                <div
                  className="h-full bg-emerald-500 rounded-full"
                  style={{
                    width: `${(data.test_size / data.dataset_size) * 100}%`
                  }}
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 pt-3">
              <div className="bg-blue-50 rounded-xl p-4">
                <p className="text-xs text-slate-500">Split Ratio</p>
                <p className="text-xl font-bold text-blue-700 mt-1">
                  {data.split_ratio || '80:20'}
                </p>
              </div>

              <div className="bg-slate-50 rounded-xl p-4">
                <p className="text-xs text-slate-500">Random State</p>
                <p className="text-xl font-bold text-slate-800 mt-1">
                  {data.random_state ?? 42}
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Model comparison */}
      <div className={panel}>
        <div className="flex items-center gap-2">
          <BrainCircuit className="text-blue-600" size={22} />
          <h2 className={heading}>Model Performance Comparison</h2>
        </div>
        <p className={sub}>Evaluation metrics on the held-out test dataset.</p>

        <div className="overflow-x-auto mt-5">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="p-3">Model</th>
                <th className="p-3">Accuracy</th>
                <th className="p-3">Precision</th>
                <th className="p-3">Recall</th>
                <th className="p-3">F1 Score</th>
              </tr>
            </thead>

            <tbody>
              {results.map((r, i) => (
                <tr
                  key={r.model}
                  onClick={() => setSelectedModel(i)}
                  className={`border-b border-slate-100 cursor-pointer transition ${
                    selectedModel === i
                      ? 'bg-blue-50'
                      : 'hover:bg-slate-50'
                  }`}
                >
                  <td className="p-3 font-semibold text-slate-800">
                    {r.model}
                  </td>
                  <td className="p-3 text-blue-700 font-semibold">
                    {(r.accuracy * 100).toFixed(2)}%
                  </td>
                  <td className="p-3">
                    {(r.precision * 100).toFixed(2)}%
                  </td>
                  <td className="p-3">
                    {(r.recall * 100).toFixed(2)}%
                  </td>
                  <td className="p-3">
                    {(r.f1 * 100).toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="text-xs text-slate-400 mt-3">
          Click a model row to inspect its detailed evaluation below.
        </p>
      </div>

      {/* Metrics chart */}
      <div className={panel}>
        <h2 className={heading}>Performance Metrics Visualization</h2>
        <p className={sub}>Model-wise metric comparison in percentage.</p>

        <div className="h-80 mt-5">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={metricData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="model" />
              <YAxis domain={[0, 100]} />
              <Tooltip formatter={value => `${value}%`} />
              <Legend />
              <Bar dataKey="Accuracy" fill="#3b82f6" radius={[5, 5, 0, 0]} />
              <Bar dataKey="Precision" fill="#8b5cf6" radius={[5, 5, 0, 0]} />
              <Bar dataKey="Recall" fill="#10b981" radius={[5, 5, 0, 0]} />
              <Bar dataKey="F1" fill="#f59e0b" radius={[5, 5, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Confusion matrix */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <ConfusionMatrix
          matrix={current.confusion_matrix}
          labels={classLabels}
          title={`${current.model} — Confusion Matrix`}
        />
      </div>

      {/* Classification report */}
      <div className={panel}>
        <h2 className={heading}>Class-wise Evaluation Report</h2>
        <p className={sub}>
          Precision, recall, F1 score and support for each risk category.
        </p>

        <div className="h-80 mt-5">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={classReport}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis domain={[0, 100]} />
              <Tooltip formatter={value => `${value}%`} />
              <Legend />
              <Bar dataKey="Precision" fill="#3b82f6" radius={[5, 5, 0, 0]} />
              <Bar dataKey="Recall" fill="#10b981" radius={[5, 5, 0, 0]} />
              <Bar dataKey="F1" fill="#f59e0b" radius={[5, 5, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="overflow-x-auto mt-5">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-50">
              <tr>
                <th className="p-3 text-slate-600">Risk Class</th>
                <th className="p-3 text-slate-600">Precision</th>
                <th className="p-3 text-slate-600">Recall</th>
                <th className="p-3 text-slate-600">F1</th>
                <th className="p-3 text-slate-600">Support</th>
              </tr>
            </thead>
            <tbody>
              {classReport.map(row => (
                <tr key={row.name} className="border-b border-slate-100">
                  <td className="p-3 font-semibold text-slate-800">{row.name}</td>
                  <td className="p-3">{row.Precision}%</td>
                  <td className="p-3">{row.Recall}%</td>
                  <td className="p-3">{row.F1}%</td>
                  <td className="p-3">{row.Support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Automatic Insights */}
      <div className={panel}>
        <div className="flex items-center gap-2">
          <Activity className="text-blue-600" size={22} />
          <h2 className={heading}>Pipeline Insights</h2>
        </div>

        <div className="space-y-3 mt-5">
          <div className="bg-blue-50 border border-blue-100 rounded-xl p-4">
            <p className="font-semibold text-blue-800">Best Performing Model</p>
            <p className="text-sm text-blue-700 mt-1">
              {bestModel.model} achieved {(bestModel.accuracy * 100).toFixed(2)}%
              accuracy and {(bestModel.f1 * 100).toFixed(2)}% weighted F1 score
              on this synthetic test dataset.
            </p>
          </div>

          <div className="bg-emerald-50 border border-emerald-100 rounded-xl p-4">
            <p className="font-semibold text-emerald-800">Pipeline Execution</p>
            <p className="text-sm text-emerald-700 mt-1">
              The pipeline completed data splitting, preprocessing, feature
              transformation, model training and evaluation.
            </p>
          </div>

          <div className="bg-amber-50 border border-amber-100 rounded-xl p-4">
            <p className="font-semibold text-amber-800">Model Limitation</p>
            <p className="text-sm text-amber-700 mt-1">
              Performance reflects synthetic data patterns. A high test score
              does not establish real-world validity or generalization to actual
              land acquisition projects.
            </p>
          </div>

          {classReport.length > 0 && (
            <div className="bg-slate-50 border border-slate-200 rounded-xl p-4">
              <p className="font-semibold text-slate-800">Class Analysis</p>
              <p className="text-sm text-slate-600 mt-1">
                The {current.model} model's lowest class-level F1 score is for
                <span className="font-semibold">
                  {' '}
                  {classReport.reduce((min, row) => row.F1 < min.F1 ? row : min).name}
                </span>
                {' '}at
                <span className="font-semibold">
                  {' '}
                  {classReport.reduce((min, row) => row.F1 < min.F1 ? row : min).F1}%
                </span>
                . This class may require additional evaluation and model improvement.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Disclaimer */}
      <div className="bg-slate-100 border border-slate-200 rounded-xl p-4">
        <p className="text-sm text-slate-600">
          <strong>Research disclaimer:</strong>{' '}
          {data.disclaimer ||
            'This pipeline uses synthetic data for academic and experimental purposes. Model performance is not validated against real-world government records.'}
        </p>
      </div>

    </div>
  )
}