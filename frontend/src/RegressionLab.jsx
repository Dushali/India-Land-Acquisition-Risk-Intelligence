
import { useEffect, useState } from 'react'
import API from './api'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ScatterChart, Scatter, ReferenceLine
} from 'recharts'
import {
  Activity, Target, RefreshCw, ChartNoAxesCombined,
  Info, Layers3, Award, AlertTriangle
} from 'lucide-react'

const metricInfo = {
  MAE: 'Mean Absolute Error: Average absolute difference between actual and predicted delay.',
  RMSE: 'Root Mean Squared Error: Penalizes larger prediction errors more strongly.',
  MSE: 'Mean Squared Error: Average squared prediction error.',
  'R-squared': 'R-squared: Indicates how much variation in delay is explained by the model.'
}

const formatNumber = (value) =>
  typeof value === 'number' && Number.isFinite(value)
    ? value.toFixed(2)
    : 'N/A'

function MetricCard({ title, value, subtitle, icon: Icon }) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
      <div className="flex items-center justify-between mb-3">
        <p className="text-sm font-medium text-slate-500">{title}</p>
        <div className="p-2 rounded-xl bg-indigo-50 text-indigo-600">
          <Icon size={19} />
        </div>
      </div>
      <div className="text-2xl font-bold text-slate-800">{value}</div>
      <p className="text-xs text-slate-500 mt-2">{subtitle}</p>
    </div>
  )
}

function Section({ title, subtitle, children }) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 lg:p-6 shadow-sm">
      <div className="mb-5">
        <h2 className="text-lg font-bold text-slate-800">{title}</h2>
        {subtitle && <p className="text-sm text-slate-500 mt-1">{subtitle}</p>}
      </div>
      {children}
    </div>
  )
}

export default function RegressionLab() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selectedModel, setSelectedModel] = useState('Linear Regression')
  const [comparisonMetric, setComparisonMetric] = useState('MAE')

  const fetchData = async () => {
    setLoading(true)
    setError('')

    try {
      const response = await API.get('/regression-lab')
      setData(response.data)

      if (response.data.results?.length) {
        setSelectedModel(response.data.results[0].algorithm)
      }
    } catch (err) {
      setError('Unable to load regression analysis. Check whether the Flask backend is running.')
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
        <RefreshCw className="animate-spin text-indigo-600 mb-4" size={30} />
        <p className="text-slate-500">Running regression models...</p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="bg-red-50 border border-red-200 rounded-2xl p-6 text-red-700">
        <p className="font-semibold">{error}</p>
        <button
          onClick={fetchData}
          className="mt-4 px-4 py-2 rounded-lg bg-red-600 text-white text-sm"
        >
          Retry
        </button>
      </div>
    )
  }

  if (!data) return null

  const results = data.results || []

  const predictionData =
    Array.isArray(data.prediction_data)
      ? data.prediction_data
      : data.prediction_data?.[selectedModel] || []

  const featureImportance = data.feature_importance || []

  const bestModel = results.length
    ? results.reduce((best, current) =>
        current.mae < best.mae ? current : best
      )
    : null

  const selected =
    results.find((m) => m.algorithm === selectedModel) || results[0]

  const comparisonData = results.map((model) => ({
    algorithm: model.algorithm,
    MAE: model.mae,
    RMSE: model.rmse,
    MSE: model.mse,
    'R-squared': model.r2,
  }))

  const scatterData = predictionData.map((item) => ({
    actual: item.actual,
    predicted: item.predicted,
  }))

  const residualData = predictionData.map((item, index) => ({
    index: index + 1,
    residual: item.residual,
    actual: item.actual,
    predicted: item.predicted,
  }))

  const maxActual = Math.max(0, ...predictionData.map((d) => d.actual || 0))
  const maxPredicted = Math.max(0, ...predictionData.map((d) => d.predicted || 0))
  const scatterMax = Math.max(maxActual, maxPredicted, 1) * 1.1

  const meanResidual = residualData.length
    ? residualData.reduce((sum, d) => sum + (d.residual || 0), 0) / residualData.length
    : 0

  const maxResidual = residualData.length
    ? Math.max(...residualData.map((d) => d.residual || 0))
    : 0

  const minResidual = residualData.length
    ? Math.min(...residualData.map((d) => d.residual || 0))
    : 0

  return (
    <div className="space-y-6">

      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-2">
            <div className="p-2 rounded-xl bg-indigo-100 text-indigo-700">
              <ChartNoAxesCombined size={22} />
            </div>
            <span className="text-sm font-semibold text-indigo-600">
              Machine Learning · Unit IV
            </span>
          </div>

          <h1 className="text-2xl lg:text-3xl font-bold text-slate-900">
            Regression Lab
          </h1>

          <p className="text-slate-500 mt-2 max-w-3xl">
            Evaluate regression algorithms for estimating land acquisition
            project delays and compare prediction performance.
          </p>
        </div>

        <button
          onClick={fetchData}
          className="flex items-center gap-2 px-4 py-2.5 rounded-xl
          border border-slate-200 bg-white hover:bg-slate-50 text-sm
          font-medium text-slate-700 transition"
        >
          <RefreshCw size={16} />
          Refresh Analysis
        </button>
      </div>

      {/* Summary cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <MetricCard
          title="Models Evaluated"
          value={results.length}
          subtitle="Regression algorithms"
          icon={Layers3}
        />

        <MetricCard
          title="Best Model"
          value={bestModel?.algorithm || 'N/A'}
          subtitle="Based on lowest MAE"
          icon={Award}
        />

        <MetricCard
          title="Best MAE"
          value={formatNumber(bestModel?.mae)}
          subtitle="Average absolute prediction error"
          icon={Target}
        />

        <MetricCard
          title="Test Samples"
          value={data.test_size ?? predictionData.length}
          subtitle="Held-out evaluation records"
          icon={Activity}
        />
      </div>

      {/* Dataset split */}
      <div className="bg-indigo-50 border border-indigo-100 rounded-2xl p-5">
        <div className="flex items-start gap-3">
          <Info className="text-indigo-600 mt-1 shrink-0" size={20} />
          <div>
            <h3 className="font-semibold text-indigo-900">
              Model Evaluation Configuration
            </h3>
            <p className="text-sm text-indigo-800 mt-1">
              Dataset split: 80% training and 20% testing. Models predict
              project delay duration in days using project, administrative,
              financial and legal attributes.
            </p>
            <div className="flex flex-wrap gap-3 mt-3">
              <span className="bg-white px-3 py-1.5 rounded-lg text-sm text-indigo-800 border border-indigo-100">
                Train: {data.train_size}
              </span>
              <span className="bg-white px-3 py-1.5 rounded-lg text-sm text-indigo-800 border border-indigo-100">
                Test: {data.test_size}
              </span>
              <span className="bg-white px-3 py-1.5 rounded-lg text-sm text-indigo-800 border border-indigo-100">
                Target: {data.target || 'delay_days'}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Model comparison */}
      <Section
        title="Regression Model Comparison"
        subtitle="Switch between evaluation metrics to compare all four algorithms. Lower error values are better; higher R-squared is better."
      >
        <div className="flex flex-wrap gap-2 mb-4">
          {['MAE', 'RMSE', 'MSE', 'R-squared'].map((metric) => (
            <button
              key={metric}
              onClick={() => setComparisonMetric(metric)}
              className={`px-4 py-2 rounded-lg text-sm font-medium transition ${
                comparisonMetric === metric
                  ? 'bg-indigo-600 text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              {metric}
            </button>
          ))}
        </div>

        <div className="h-[380px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={comparisonData}
              layout="vertical"
              margin={{ top: 10, right: 30, left: 35, bottom: 10 }}
            >
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" />
              <YAxis
                dataKey="algorithm"
                type="category"
                width={150}
                tick={{ fontSize: 12 }}
              />
              <Tooltip formatter={(value) => formatNumber(value)} />
              <Bar
                dataKey={comparisonMetric}
                fill="#6366f1"
                radius={[0, 5, 5, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-3 mt-5">
          {results.map((model) => (
            <button
              key={model.algorithm}
              onClick={() => setSelectedModel(model.algorithm)}
              className={`text-left p-4 rounded-xl border transition ${
                selectedModel === model.algorithm
                  ? 'border-indigo-500 bg-indigo-50 ring-1 ring-indigo-200'
                  : 'border-slate-200 hover:border-indigo-300'
              }`}
            >
              <p className="font-semibold text-slate-800">{model.algorithm}</p>
              <div className="mt-3 space-y-1 text-sm">
                <p className="text-slate-600">
                  MAE: <span className="font-semibold">{formatNumber(model.mae)}</span>
                </p>
                <p className="text-slate-600">
                  RMSE: <span className="font-semibold">{formatNumber(model.rmse)}</span>
                </p>
                <p className="text-slate-600">
                  R-squared: <span className="font-semibold">{formatNumber(model.r2)}</span>
                </p>
              </div>
            </button>
          ))}
        </div>
      </Section>

      {/* Model inspector */}
      <Section
        title="Model Inspector"
        subtitle="Detailed performance metrics for the selected algorithm."
      >
        <div className="flex flex-wrap gap-2 mb-5">
          {results.map((model) => (
            <button
              key={model.algorithm}
              onClick={() => setSelectedModel(model.algorithm)}
              className={`px-4 py-2 rounded-lg text-sm font-medium transition ${
                selectedModel === model.algorithm
                  ? 'bg-indigo-600 text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              {model.algorithm}
            </button>
          ))}
        </div>

        {selected && (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              ['MAE', selected.mae],
              ['RMSE', selected.rmse],
              ['MSE', selected.mse],
              ['R-squared', selected.r2],
            ].map(([label, value]) => (
              <div
                key={label}
                className="rounded-xl bg-slate-50 border border-slate-200 p-4"
              >
                <div className="flex items-center justify-between">
                  <p className="text-sm font-medium text-slate-600">{label}</p>
                  <div className="group relative">
                    <Info size={15} className="text-slate-400" />
                    <div className="hidden group-hover:block absolute z-20 right-0 top-6 w-64 bg-slate-900 text-white text-xs rounded-lg p-3 shadow-lg">
                      {metricInfo[label]}
                    </div>
                  </div>
                </div>
                <p className="text-2xl font-bold text-slate-800 mt-2">
                  {formatNumber(value)}
                </p>
              </div>
            ))}
          </div>
        )}
      </Section>

      {/* Actual vs Predicted */}
      <Section
        title="Actual vs Predicted Delay"
        subtitle={`Showing prediction sample for ${selectedModel}. Points closer to the diagonal reference line indicate more accurate predictions.`}
      >
        <div className="h-[420px]">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 20, right: 25, bottom: 25, left: 20 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis
                type="number"
                dataKey="actual"
                name="Actual Delay"
                domain={[0, scatterMax]}
                label={{
                  value: 'Actual Delay (days)',
                  position: 'insideBottom',
                  offset: -15,
                }}
              />
              <YAxis
                type="number"
                dataKey="predicted"
                name="Predicted Delay"
                domain={[0, scatterMax]}
                label={{
                  value: 'Predicted Delay (days)',
                  angle: -90,
                  position: 'insideLeft',
                }}
              />
              <Tooltip
                cursor={{ strokeDasharray: '3 3' }}
                formatter={(value) => formatNumber(value)}
              />
              <ReferenceLine
                segment={[
                  { x: 0, y: 0 },
                  { x: scatterMax, y: scatterMax },
                ]}
                stroke="#ef4444"
                strokeDasharray="5 5"
              />
              <Scatter
                name="Predictions"
                data={scatterData}
                fill="#6366f1"
                opacity={0.65}
              />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
        <p className="text-xs text-slate-500 mt-2">
          <span className="text-red-500 font-semibold">Dashed diagonal:</span>
          ideal prediction line (actual = predicted).
        </p>
      </Section>

      {/* Residual Analysis */}
      <Section
        title="Residual Analysis"
        subtitle={`Residual = Actual Delay − Predicted Delay. Showing errors for ${selectedModel}. Positive residuals indicate underprediction; negative residuals indicate overprediction.`}
      >
        <div className="h-[350px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={residualData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="index" tick={{ fontSize: 11 }} />
              <YAxis />
              <Tooltip formatter={(value) => formatNumber(value)} />
              <ReferenceLine y={0} stroke="#64748b" />
              <Bar
                dataKey="residual"
                fill="#f59e0b"
                radius={[3, 3, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mt-4">
          <div className="p-4 bg-slate-50 rounded-xl border border-slate-200">
            <p className="text-sm text-slate-500">Mean Residual</p>
            <p className="text-xl font-bold mt-1">{formatNumber(meanResidual)}</p>
          </div>

          <div className="p-4 bg-slate-50 rounded-xl border border-slate-200">
            <p className="text-sm text-slate-500">Maximum Residual</p>
            <p className="text-xl font-bold mt-1">{formatNumber(maxResidual)}</p>
          </div>

          <div className="p-4 bg-slate-50 rounded-xl border border-slate-200">
            <p className="text-sm text-slate-500">Minimum Residual</p>
            <p className="text-xl font-bold mt-1">{formatNumber(minResidual)}</p>
          </div>
        </div>
      </Section>

      {/* Feature Importance */}
      <Section
        title="Regression Feature Importance"
        subtitle="Relative feature importance estimated from tree-based regression models. These values indicate model reliance, not causation."
      >
        {featureImportance.length > 0 ? (
          <div className="h-[420px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={featureImportance}
                layout="vertical"
                margin={{ top: 10, right: 30, left: 40, bottom: 10 }}
              >
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={180}
                  tick={{ fontSize: 12 }}
                />
                <Tooltip formatter={(value) => formatNumber(value)} />
                <Bar
                  dataKey="importance"
                  fill="#10b981"
                  radius={[0, 5, 5, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <p className="text-slate-500">Feature importance unavailable.</p>
        )}
      </Section>

      {/* Interpretation */}
      <Section title="How to Interpret Regression Metrics">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="p-4 rounded-xl border border-slate-200 bg-slate-50">
            <h3 className="font-semibold text-slate-800">MAE & RMSE</h3>
            <p className="text-sm text-slate-600 mt-2">
              These metrics measure prediction errors in days. Smaller values
              indicate predictions closer to actual delay durations. RMSE
              penalizes large errors more heavily.
            </p>
          </div>

          <div className="p-4 rounded-xl border border-slate-200 bg-slate-50">
            <h3 className="font-semibold text-slate-800">R-squared Score</h3>
            <p className="text-sm text-slate-600 mt-2">
              R-squared measures how much variation in the target is explained by
              the model. Values closer to 1 generally indicate better fit,
              while negative values indicate performance worse than predicting
              the test-set mean.
            </p>
          </div>

          <div className="p-4 rounded-xl border border-slate-200 bg-slate-50">
            <h3 className="font-semibold text-slate-800">Residuals</h3>
            <p className="text-sm text-slate-600 mt-2">
              Residuals help identify prediction bias and unusually large
              errors. A healthy model should not show a systematic pattern
              in its errors.
            </p>
          </div>

          <div className="p-4 rounded-xl border border-slate-200 bg-slate-50">
            <h3 className="font-semibold text-slate-800">Feature Importance</h3>
            <p className="text-sm text-slate-600 mt-2">
              Feature importance estimates which inputs contributed most
              to tree-model predictions. Importance does not establish
              a causal relationship.
            </p>
          </div>
        </div>
      </Section>

      {/* Disclaimer */}
      <div className="bg-amber-50 border border-amber-200 rounded-2xl p-5">
        <div className="flex items-start gap-3">
          <AlertTriangle size={20} className="text-amber-600 mt-1 shrink-0" />
          <div>
            <h3 className="font-semibold text-amber-900">
              Synthetic Dataset Disclaimer
            </h3>
            <p className="text-sm text-amber-800 mt-2">
              {data.disclaimer ||
                'This analysis uses synthetic data for educational and demonstration purposes. Model performance does not represent validated real-world land acquisition delay predictions.'}
            </p>
          </div>
        </div>
      </div>

    </div>
  )
}
