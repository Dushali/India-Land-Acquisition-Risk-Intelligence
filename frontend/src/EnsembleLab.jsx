
import { useEffect, useState } from 'react'
import API from './api'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer
} from 'recharts'
import {
  BrainCircuit,
  Database,
  Target,
  Award,
  Lightbulb,
  RefreshCw,
  AlertTriangle
} from 'lucide-react'

function MetricCard({ title, value, subtitle, icon: Icon }) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-sm text-slate-500">{title}</p>
          <h3 className="text-2xl font-bold text-slate-800 mt-2">
            {value}
          </h3>
          <p className="text-xs text-slate-400 mt-1">{subtitle}</p>
        </div>

        <div className="p-3 rounded-xl bg-indigo-50 text-indigo-600">
          <Icon size={22} />
        </div>
      </div>
    </div>
  )
}

const formatPercent = (value) => {
  const number = Number(value)

  return Number.isFinite(number)
    ? `${(number * 100).toFixed(2)}%`
    : 'N/A'
}

export default function EnsembleLab() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadResults = async () => {
    setLoading(true)
    setError('')

    try {
      const response = await API.get('/ensemble-lab')
      setData(response.data)
    } catch (err) {
      setError(
        err.response?.data?.error ||
        'Unable to load model performance. Check the backend connection.'
      )
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadResults()
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center p-20">
        <RefreshCw className="animate-spin text-indigo-600" />
        <span className="ml-3 text-slate-500">
          Loading saved model evaluation...
        </span>
      </div>
    )
  }

  if (error) {
    return (
      <div className="bg-red-50 border border-red-200 text-red-700 rounded-2xl p-6">
        <div className="flex items-center gap-2 font-semibold">
          <AlertTriangle size={19} />
          Model performance unavailable
        </div>

        <p className="mt-2 text-sm">{error}</p>

        <button
          onClick={loadResults}
          className="mt-4 px-4 py-2 rounded-lg bg-red-600 text-white text-sm font-medium hover:bg-red-700"
        >
          Retry
        </button>
      </div>
    )
  }

  const results = Array.isArray(data?.results)
    ? data.results
    : []

  const model = results[0]

  const featureImportance = Array.isArray(data?.feature_importance)
    ? data.feature_importance
        .filter(
          (item) =>
            item &&
            Number.isFinite(Number(item.importance))
        )
        .slice(0, 12)
    : []

  const classes = Array.isArray(data?.classes)
    ? data.classes
    : []

  const matrix = Array.isArray(model?.confusion_matrix)
    ? model.confusion_matrix
    : []

  if (!model) {
    return (
      <div className="bg-amber-50 border border-amber-200 text-amber-800 rounded-2xl p-6">
        No saved model evaluation was returned by the backend.
        Check backend/models/metrics.json.
      </div>
    )
  }

  const metrics = [
    { key: 'accuracy', label: 'Accuracy' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall', label: 'Recall' },
    { key: 'f1_score', label: 'F1 Score' },
    { key: 'roc_auc', label: 'ROC-AUC' }
  ]

  const chartData = metrics
    .filter(
      ({ key }) =>
        model[key] !== null &&
        model[key] !== undefined &&
        Number.isFinite(Number(model[key]))
    )
    .map(({ key, label }) => ({
      metric: label,
      score: Number(model[key])
    }))

  return (
    <div className="space-y-6">

      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-slate-800">
          Model Performance & Feature Analysis
        </h1>

        <p className="text-slate-500 mt-1">
          Evaluation of the saved Random Forest classifier using
          the held-out synthetic test dataset.
        </p>
      </div>

      {/* Overview Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">

        <MetricCard
          title="Model Evaluated"
          value="1"
          subtitle={model.algorithm}
          icon={BrainCircuit}
        />

        <MetricCard
          title="Test Accuracy"
          value={formatPercent(model.accuracy)}
          subtitle="Held-out test records"
          icon={Target}
        />

        <MetricCard
          title="Weighted F1 Score"
          value={formatPercent(model.f1_score)}
          subtitle="Weighted across risk classes"
          icon={Award}
        />

        <MetricCard
          title="Features Ranked"
          value={featureImportance.length}
          subtitle="Saved model feature importance"
          icon={Lightbulb}
        />

      </div>

      {/* Dataset Split */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">

        <MetricCard
          title="Training Records"
          value={Number(data.train_size || 0).toLocaleString()}
          subtitle="Records used to fit the saved classifier"
          icon={Database}
        />

        <MetricCard
          title="Testing Records"
          value={Number(data.test_size || 0).toLocaleString()}
          subtitle="Held-out records used for evaluation"
          icon={Target}
        />

      </div>

      {/* Classification Performance */}
      <section className="bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">

        <div className="p-6 border-b border-slate-100">
          <h2 className="text-xl font-semibold text-slate-800">
            Classification Performance
          </h2>

          <p className="text-sm text-slate-500 mt-1">
            Evaluation metrics for {model.algorithm}.
            Values are shown as percentages.
          </p>
        </div>

        <div className="p-5 md:p-7">

          {chartData.length ? (
            <div className="h-[340px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  margin={{
                    top: 15,
                    right: 20,
                    left: 5,
                    bottom: 10
                  }}
                >

                  <CartesianGrid
                    stroke="#e2e8f0"
                    strokeDasharray="3 6"
                    vertical={false}
                  />

                  <XAxis
                    dataKey="metric"
                    axisLine={false}
                    tickLine={false}
                    tick={{
                      fill: '#64748b',
                      fontSize: 12
                    }}
                  />

                  <YAxis
                    domain={[0, 1]}
                    ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
                    tickFormatter={(value) =>
                      `${Math.round(value * 100)}%`
                    }
                    axisLine={false}
                    tickLine={false}
                    tick={{
                      fill: '#94a3b8',
                      fontSize: 11
                    }}
                  />

                  <Tooltip
                    formatter={(value) => [
                      `${(Number(value) * 100).toFixed(2)}%`,
                      'Score'
                    ]}
                    contentStyle={{
                      background: '#fff',
                      border: '1px solid #e2e8f0',
                      borderRadius: '12px'
                    }}
                  />

                  <Bar
                    dataKey="score"
                    name="Score"
                    fill="#6366f1"
                    radius={[7, 7, 0, 0]}
                    barSize={42}
                  />

                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-sm text-slate-500">
              No classification metrics are available.
            </p>
          )}

        </div>

        <div className="px-6 py-4 bg-slate-50 border-t border-slate-100">
          <p className="text-xs text-slate-500">
            These metrics describe performance on the held-out
            synthetic test split; they are not evidence of
            real-world government-project accuracy.
          </p>
        </div>

      </section>

      {/* Feature Importance */}
      <section className="bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">

        <div className="p-6 border-b border-slate-100">
          <h2 className="text-xl font-semibold text-slate-800">
            Random Forest Feature Importance
          </h2>

          <p className="text-sm text-slate-500 mt-1">
            Features ranked by their importance in the saved
            classifier. Importance indicates model reliance,
            not causation.
          </p>
        </div>

        <div className="p-5 md:p-7">

          {featureImportance.length ? (
            <div className="h-[430px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={featureImportance}
                  layout="vertical"
                  margin={{
                    top: 10,
                    right: 25,
                    left: 15,
                    bottom: 10
                  }}
                >

                  <CartesianGrid
                    stroke="#e2e8f0"
                    strokeDasharray="3 6"
                    horizontal={false}
                  />

                  <XAxis
                    type="number"
                    axisLine={false}
                    tickLine={false}
                    tick={{
                      fill: '#94a3b8',
                      fontSize: 11
                    }}
                    tickFormatter={(value) =>
                      Number(value).toFixed(3)
                    }
                  />

                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={190}
                    axisLine={false}
                    tickLine={false}
                    tick={{
                      fill: '#475569',
                      fontSize: 11
                    }}
                  />

                  <Tooltip
                    formatter={(value) => [
                      Number(value).toFixed(5),
                      'Importance'
                    ]}
                    contentStyle={{
                      background: '#fff',
                      border: '1px solid #e2e8f0',
                      borderRadius: '12px'
                    }}
                  />

                  <Bar
                    dataKey="importance"
                    fill="#6366f1"
                    radius={[0, 6, 6, 0]}
                    barSize={18}
                  />

                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-sm text-slate-500">
              Feature importance is unavailable. Check that
              feature_importance.csv exists or that the saved
              classifier exposes feature importances.
            </p>
          )}

        </div>

      </section>

      {/* Confusion Matrix */}
      <section className="bg-white border border-slate-200 rounded-2xl shadow-sm p-5">

        <h2 className="text-lg font-semibold text-slate-800 mb-2">
          Confusion Matrix
        </h2>

        <p className="text-sm text-slate-500 mb-4">
          Rows represent actual risk classes; columns represent
          predicted risk classes.
        </p>

        {matrix.length > 0 && classes.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-center border-separate border-spacing-2">

              <thead>
                <tr>
                  <th className="p-2 text-xs text-slate-500">
                    Actual / Predicted
                  </th>

                  {classes.map((className) => (
                    <th
                      key={className}
                      className="p-2 text-sm text-slate-700"
                    >
                      {className}
                    </th>
                  ))}
                </tr>
              </thead>

              <tbody>
                {matrix.map((row, rowIndex) => (
                  <tr key={rowIndex}>

                    <th className="p-2 text-sm text-slate-700">
                      {classes[rowIndex] || `Class ${rowIndex + 1}`}
                    </th>

                    {row.map((value, colIndex) => (
                      <td
                        key={colIndex}
                        className={`p-4 rounded-xl font-semibold ${
                          rowIndex === colIndex
                            ? 'bg-green-100 text-green-800'
                            : 'bg-slate-100 text-slate-700'
                        }`}
                      >
                        {Number(value).toLocaleString()}
                      </td>
                    ))}

                  </tr>
                ))}
              </tbody>

            </table>
          </div>
        ) : (
          <p className="text-sm text-slate-500">
            Confusion matrix is not available in the saved metrics.
          </p>
        )}

      </section>

      {/* Model Explanation */}
      <section className="bg-indigo-50 border border-indigo-100 rounded-2xl p-5">

        <h2 className="font-semibold text-indigo-900 mb-2">
          How to Interpret This Analysis
        </h2>

        <p className="text-sm text-indigo-800">
          The Random Forest classifier combines predictions
          from multiple decision trees. The confusion matrix
          shows correct and incorrect classifications, while
          feature importance describes which input variables
          the fitted model relied on most. These are statistical
          model explanations, not causal findings.
        </p>

      </section>

      {/* Disclaimer */}
      <div className="bg-amber-50 border border-amber-200 rounded-xl p-4">

        <p className="text-sm text-amber-800">
          <strong>Research Disclaimer:</strong>{' '}
          {data.disclaimer ||
            'This project uses synthetic data for academic demonstration and is not validated against real government records.'}
        </p>

      </div>

    </div>
  )
}
