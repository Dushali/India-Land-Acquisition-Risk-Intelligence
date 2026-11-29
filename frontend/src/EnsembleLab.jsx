
import { useEffect, useState } from 'react'
import API from './api'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, ReferenceLine
} from 'recharts'
import {
  BrainCircuit, Layers3, SlidersHorizontal,
  RefreshCw, Lightbulb, TrendingUp, Award,
  Sparkles, Search
} from 'lucide-react'

const metricLabels = {
  accuracy: 'Accuracy',
  precision: 'Precision',
  recall: 'Recall',
  f1_score: 'F1 Score',
  roc_auc: 'ROC-AUC'
}

const metricKeys = Object.keys(metricLabels)

function MetricCard({ title, value, subtitle, icon: Icon }) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
      <div className="flex items-start justify-between">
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

export default function EnsembleLab() {
  const [data, setData] = useState(null)
  const [selectedModel, setSelectedModel] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  // Explainability states
  const [explainData, setExplainData] = useState(null)
  const [projectIndex, setProjectIndex] = useState(0)
  const [explainLoading, setExplainLoading] = useState(false)
  const [explainError, setExplainError] = useState('')

  useEffect(() => {
    API.get('/ensemble-lab')
      .then((res) => {
        setData(res.data)

        if (res.data.results?.length) {
          setSelectedModel(res.data.results[0].algorithm)
        }
      })
      .catch(() => {
        setError('Unable to load Ensemble Lab. Check the backend server.')
      })
      .finally(() => {
        setLoading(false)
      })
  }, [])

  // Load SHAP and LIME explanations
  const fetchExplanation = async (index) => {
    setExplainLoading(true)
    setExplainError('')

    try {
      const res = await API.get(`/explainability?index=${index}`)
      setExplainData(res.data)
    } catch (err) {
      setExplainError(
        'Unable to load explainability analysis. Check the backend API.'
      )
    } finally {
      setExplainLoading(false)
    }
  }

  useEffect(() => {
    fetchExplanation(projectIndex)
  }, [projectIndex])

  if (loading) {
    return (
      <div className="flex items-center justify-center p-20">
        <RefreshCw className="animate-spin text-indigo-600" />
        <span className="ml-3 text-slate-500">
          Training ensemble models...
        </span>
      </div>
    )
  }

  if (error) {
    return (
      <div className="p-6 text-red-600">
        {error}
      </div>
    )
  }

  const results = data.results || []

  const selected = results.find(
    (model) => model.algorithm === selectedModel
  )

  const bestModel = results[0]

  const chartData = results.map((model) => ({
    algorithm: model.algorithm,
    Accuracy: model.accuracy,
    Precision: model.precision,
    Recall: model.recall,
    'F1 Score': model.f1_score,
    'ROC-AUC': model.roc_auc
  }))

  // Prepare Explainability chart data
  const globalShapData = explainData?.global_shap || []

  const localShapData = (explainData?.local_shap || [])
    .map((item) => ({
      ...item,
      feature: item.feature?.replace(/^(numerical__|categorical__)/, ''),
      value: Number(item.value)
    }))
    .sort((a, b) => Math.abs(a.value) - Math.abs(b.value))

  const limeData = (explainData?.lime || [])
    .map((item) => ({
      ...item,
      feature: item.feature?.replace(/^(numerical__|categorical__)/, ''),
      weight: Number(item.weight)
    }))
    .sort((a, b) => Math.abs(a.weight) - Math.abs(b.weight))

  const probabilities = explainData?.probabilities || {}

  return (
    <div className="space-y-6">

      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-slate-800">
          Ensemble & Explainability Lab
        </h1>

        <p className="text-slate-500 mt-1">
          Explore ensemble algorithms, compare performance and
          analyze influential features.
        </p>
      </div>

      {/* Overview Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">

        <MetricCard
          title="Models Evaluated"
          value={results.length}
          subtitle="Ensemble algorithms"
          icon={Layers3}
        />

        <MetricCard
          title="Best Accuracy"
          value={`${(bestModel.accuracy * 100).toFixed(2)}%`}
          subtitle={bestModel.algorithm}
          icon={TrendingUp}
        />

        <MetricCard
          title="Best F1 Score"
          value={`${(bestModel.f1_score * 100).toFixed(2)}%`}
          subtitle={bestModel.algorithm}
          icon={Award}
        />

        <MetricCard
          title="Features Analyzed"
          value={data.feature_importance.length}
          subtitle="Top influential features"
          icon={Lightbulb}
        />

      </div>

      {/* Dataset Split */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">

        <MetricCard
          title="Training Records"
          value={data.train_size}
          subtitle="80% of dataset"
          icon={BrainCircuit}
        />

        <MetricCard
          title="Testing Records"
          value={data.test_size}
          subtitle="20% of dataset"
          icon={SlidersHorizontal}
        />

      </div>

      {/* Model Comparison */}
      <div className="bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">

        <div className="p-6 border-b border-slate-100">
          <h2 className="text-xl font-semibold text-slate-800">
            Ensemble Model Comparison
          </h2>

          <p className="text-sm text-slate-500 mt-1">
            Performance comparison across five classification metrics
          </p>
        </div>

        <div className="p-5 md:p-7">
          <div className="h-[430px]">

            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 15, right: 25, left: 10, bottom: 10 }}
                barGap={4}
                barCategoryGap="22%"
              >

                <CartesianGrid
                  stroke="#e2e8f0"
                  strokeDasharray="3 6"
                  horizontal={false}
                />

                <XAxis
                  type="number"
                  domain={[0, 1]}
                  ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
                  tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: '#94a3b8', fontSize: 12 }}
                />

                <YAxis
                  type="category"
                  dataKey="algorithm"
                  width={145}
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: '#475569', fontSize: 12 }}
                />

                <Tooltip
                  formatter={(value, name) => [
                    `${(value * 100).toFixed(2)}%`,
                    name
                  ]}
                  contentStyle={{
                    background: '#fff',
                    border: '1px solid #e2e8f0',
                    borderRadius: '12px',
                    padding: '12px'
                  }}
                />

                <Legend
                  verticalAlign="bottom"
                  iconType="circle"
                  wrapperStyle={{ paddingTop: 20, fontSize: 12 }}
                />

                <Bar dataKey="Accuracy" fill="#432ff8" barSize={12} radius={[0, 5, 5, 0]} />
                <Bar dataKey="Precision" fill="#11c43ba2" barSize={12} radius={[0, 5, 5, 0]} />
                <Bar dataKey="Recall" fill="#fc2557" barSize={12} radius={[0, 5, 5, 0]} />
                <Bar dataKey="F1 Score" fill="#f763be" barSize={12} radius={[0, 5, 5, 0]} />
                <Bar dataKey="ROC-AUC" fill="#ba0a9f" barSize={12} radius={[0, 5, 5, 0]} />

              </BarChart>
            </ResponsiveContainer>

          </div>
        </div>

        <div className="px-6 py-4 bg-slate-50 border-t border-slate-100">
          <p className="text-xs text-slate-500">
            Higher metric values indicate better performance.
            All models use the same train-test split.
          </p>
        </div>

      </div>

      {/* Feature Importance */}
      <div className="bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">

        <div className="p-6 border-b border-slate-100">
          <h2 className="text-xl font-semibold text-slate-800">
            Feature Importance Analysis
          </h2>

          <p className="text-sm text-slate-500 mt-1">
            Features ranked by average importance across tree-based models
          </p>
        </div>

        <div className="p-5 md:p-7">
          <div className="h-[450px]">

            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={data.feature_importance}
                layout="vertical"
                margin={{ top: 10, right: 30, left: 20, bottom: 10 }}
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
                  tick={{ fill: '#94a3b8', fontSize: 12 }}
                  tickFormatter={(v) => v.toFixed(3)}
                />

                <YAxis
                  type="category"
                  dataKey="feature"
                  width={180}
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: '#475569', fontSize: 11 }}
                />

                <Tooltip
                  formatter={(value) => [
                    value.toFixed(5),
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
                  fill="#3f086d9d"
                  radius={[0, 6, 6, 0]}
                  barSize={18}
                />

              </BarChart>
            </ResponsiveContainer>

          </div>
        </div>

      </div>

      {/* ================= EXPLAINABLE AI ================= */}

      <div className="space-y-6">

        {/* XAI Header */}
        <div className="bg-gradient-to-r from-indigo-600 to-violet-600 rounded-2xl p-6 text-white">

          <div className="flex items-center gap-3">
            <Sparkles size={26} />

            <div>
              <h2 className="text-xl font-bold">
                Explainable AI Analysis
              </h2>

              <p className="text-indigo-100 text-sm mt-1">
                Understand how the machine learning model
                arrives at its risk predictions.
              </p>
            </div>
          </div>

        </div>

        {/* Project Selector */}
        <div className="bg-white border border-slate-200 rounded-2xl shadow-sm p-6">

          <div className="flex items-center gap-2 mb-4">
            <Search size={20} className="text-indigo-600" />

            <h2 className="text-lg font-semibold text-slate-800">
              Project Explanation Explorer
            </h2>
          </div>

          <p className="text-sm text-slate-500 mb-4">
            Select a dataset record to investigate its
            predicted risk category and model explanations.
          </p>

          <div className="flex flex-col sm:flex-row sm:items-end gap-4">

            <div className="flex-1">
              <label className="block text-sm font-medium text-slate-700 mb-2">
                Dataset Record Index
              </label>

              <input
                type="number"
                min="0"
                value={projectIndex}
                onChange={(e) => {
                  const value = Math.max(
                    0,
                    parseInt(e.target.value) || 0
                  )
                  setProjectIndex(value)
                }}
                className="w-full sm:max-w-xs border border-slate-200 rounded-xl px-4 py-3 outline-none focus:ring-2 focus:ring-indigo-500"
              />
            </div>

            <button
              onClick={() => fetchExplanation(projectIndex)}
              disabled={explainLoading}
              className="px-5 py-3 rounded-xl bg-indigo-600 text-white font-medium hover:bg-indigo-700 disabled:opacity-50 flex items-center justify-center gap-2"
            >
              <RefreshCw
                size={18}
                className={explainLoading ? 'animate-spin' : ''}
              />
              Analyze Record
            </button>

          </div>

        </div>

        {/* Loading */}
        {explainLoading && (
          <div className="flex items-center justify-center p-12 bg-white border border-slate-200 rounded-2xl">
            <RefreshCw className="animate-spin text-indigo-600" />
            <span className="ml-3 text-slate-500">
              Calculating SHAP and LIME explanations...
            </span>
          </div>
        )}

        {/* Explainability Error */}
        {explainError && !explainLoading && (
          <div className="bg-red-50 border border-red-200 text-red-700 p-5 rounded-xl">
            {explainError}
          </div>
        )}

        {/* XAI Results */}
        {explainData && !explainLoading && !explainError && (

          <div className="space-y-6">

            {/* Prediction */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">

              <div className="bg-white border border-slate-200 rounded-2xl shadow-sm p-6">

                <p className="text-sm text-slate-500">
                  Selected Record
                </p>

                <h3 className="text-2xl font-bold text-slate-800 mt-2">
                  #{explainData.project_index}
                </h3>

                <p className="text-xs text-slate-400 mt-1">
                  Dataset index
                </p>

              </div>

              <div className="bg-white border border-slate-200 rounded-2xl shadow-sm p-6">

                <p className="text-sm text-slate-500">
                  Predicted Risk
                </p>

                <h3 className={`text-3xl font-bold mt-2 ${
                  explainData.prediction === 'High'
                    ? 'text-red-600'
                    : explainData.prediction === 'Medium'
                    ? 'text-amber-600'
                    : 'text-green-600'
                }`}>
                  {explainData.prediction}
                </h3>

                <p className="text-xs text-slate-400 mt-1">
                  Random Forest prediction
                </p>

              </div>

              <div className="bg-white border border-slate-200 rounded-2xl shadow-sm p-6">

                <p className="text-sm text-slate-500">
                  Prediction Confidence
                </p>

                <h3 className="text-3xl font-bold text-indigo-600 mt-2">
                  {(
                    (probabilities[explainData.prediction] || 0) * 100
                  ).toFixed(2)}%
                </h3>

                <p className="text-xs text-slate-400 mt-1">
                  Predicted class probability
                </p>

              </div>

            </div>

            {/* Probability Distribution */}
            <div className="bg-white border border-slate-200 rounded-2xl shadow-sm p-6">

              <h2 className="text-lg font-semibold text-slate-800 mb-4">
                Risk Probability Distribution
              </h2>

              <div className="space-y-4">

                {explainData.classes.map((className) => {

                  const probability = probabilities[className] || 0

                  return (
                    <div key={className}>

                      <div className="flex justify-between mb-2">

                        <span className="text-sm font-medium text-slate-700">
                          {className} Risk
                        </span>

                        <span className="text-sm font-semibold text-slate-800">
                          {(probability * 100).toFixed(2)}%
                        </span>

                      </div>

                      <div className="w-full bg-slate-100 rounded-full h-3 overflow-hidden">

                        <div
                          className={`h-3 rounded-full ${
                            className === 'High'
                              ? 'bg-red-500'
                              : className === 'Medium'
                              ? 'bg-amber-500'
                              : 'bg-green-500'
                          }`}
                          style={{
                            width: `${probability * 100}%`
                          }}
                        />

                      </div>

                    </div>
                  )
                })}

              </div>

            </div>

            {/* Global SHAP */}
            <div className="bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">

              <div className="p-6 border-b border-slate-100">

                <h2 className="text-xl font-semibold text-slate-800">
                  Global SHAP Feature Impact
                </h2>

                <p className="text-sm text-slate-500 mt-1">
                  Average absolute SHAP values across sampled
                  test records. Higher values indicate greater
                  contribution to model predictions.
                </p>

              </div>

              <div className="p-5 md:p-7">

                <div className="h-[430px]">

                  <ResponsiveContainer width="100%" height="100%">

                    <BarChart
                      data={globalShapData}
                      layout="vertical"
                      margin={{ top: 10, right: 30, left: 20, bottom: 10 }}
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
                        tick={{ fill: '#94a3b8', fontSize: 12 }}
                        tickFormatter={(v) => v.toFixed(3)}
                      />

                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={180}
                        axisLine={false}
                        tickLine={false}
                        tick={{ fill: '#475569', fontSize: 11 }}
                      />

                      <Tooltip
                        formatter={(value) => [
                          Number(value).toFixed(5),
                          'Mean |SHAP value|'
                        ]}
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

              </div>

              <div className="px-6 py-4 bg-slate-50 border-t border-slate-100">

                <p className="text-xs text-slate-500">
                  Global SHAP estimates the overall influence of
                  individual features on model output. It does not
                  establish causal relationships.
                </p>

              </div>

            </div>

            {/* Local SHAP */}
            <div className="bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">

              <div className="p-6 border-b border-slate-100">

                <h2 className="text-xl font-semibold text-slate-800">
                  Local SHAP Explanation
                </h2>

                <p className="text-sm text-slate-500 mt-1">
                  Feature contributions for the selected record.
                  Positive and negative values represent opposing
                  directions in the model output.
                </p>

              </div>

              <div className="p-5 md:p-7">

                <div className="h-[430px]">

                  <ResponsiveContainer width="100%" height="100%">

                    <BarChart
                      data={localShapData}
                      layout="vertical"
                      margin={{ top: 10, right: 30, left: 20, bottom: 10 }}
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
                        tick={{ fill: '#94a3b8', fontSize: 12 }}
                      />

                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={200}
                        axisLine={false}
                        tickLine={false}
                        tick={{ fill: '#475569', fontSize: 11 }}
                      />

                      <ReferenceLine x={0} stroke="#64748b" />

                      <Tooltip
                        formatter={(value) => [
                          Number(value).toFixed(5),
                          'SHAP Contribution'
                        ]}
                      />

                      <Bar
                        dataKey="value"
                        radius={[5, 5, 5, 5]}
                        barSize={18}
                        fill="#6366f1"
                      />

                    </BarChart>

                  </ResponsiveContainer>

                </div>

              </div>

              <div className="px-6 py-4 bg-slate-50 border-t border-slate-100">

                <p className="text-xs text-slate-500">
                  SHAP values show how features contribute to
                  model output relative to its baseline.
                  Their direction is model-output dependent and
                  should not automatically be interpreted as a
                  direct increase or decrease in risk probability.
                </p>

              </div>

            </div>

            {/* LIME */}
            <div className="bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">

              <div className="p-6 border-b border-slate-100">

                <h2 className="text-xl font-semibold text-slate-800">
                  LIME Local Explanation
                </h2>

                <p className="text-sm text-slate-500 mt-1">
                  Local feature weights generated by LIME
                  to approximate the model around the selected record.
                </p>

              </div>

              <div className="p-5 md:p-7">

                <div className="h-[430px]">

                  <ResponsiveContainer width="100%" height="100%">

                    <BarChart
                      data={limeData}
                      layout="vertical"
                      margin={{ top: 10, right: 30, left: 20, bottom: 10 }}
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
                        tick={{ fill: '#94a3b8', fontSize: 12 }}
                      />

                      <YAxis
                        type="category"
                        dataKey="feature"
                        width={200}
                        axisLine={false}
                        tickLine={false}
                        tick={{ fill: '#475569', fontSize: 11 }}
                      />

                      <ReferenceLine x={0} stroke="#64748b" />

                      <Tooltip
                        formatter={(value) => [
                          Number(value).toFixed(5),
                          'LIME Weight'
                        ]}
                      />

                      <Bar
                        dataKey="weight"
                        fill="#8b5cf6"
                        radius={[5, 5, 5, 5]}
                        barSize={18}
                      />

                    </BarChart>

                  </ResponsiveContainer>

                </div>

              </div>

              <div className="px-6 py-4 bg-slate-50 border-t border-slate-100">

                <p className="text-xs text-slate-500">
                  LIME fits a locally interpretable approximation
                  of the prediction model. Its weights are local
                  approximation coefficients, not causal effects.
                </p>

              </div>

            </div>

            {/* Explainability Summary */}
            <div className="bg-indigo-50 border border-indigo-100 rounded-2xl p-6">

              <h2 className="font-semibold text-indigo-900 mb-3">
                Understanding the Explainability Methods
              </h2>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-5 text-sm">

                <div>

                  <p className="font-semibold text-indigo-800">
                    Global SHAP
                  </p>

                  <p className="text-indigo-700 mt-2">
                    Explains overall feature influence across
                    multiple dataset records using average
                    absolute SHAP values.
                  </p>

                </div>

                <div>

                  <p className="font-semibold text-indigo-800">
                    Local SHAP
                  </p>

                  <p className="text-indigo-700 mt-2">
                    Decomposes an individual prediction into
                    feature contributions relative to a
                    reference prediction.
                  </p>

                </div>

                <div>

                  <p className="font-semibold text-indigo-800">
                    LIME
                  </p>

                  <p className="text-indigo-700 mt-2">
                    Builds a locally interpretable approximation
                    to understand how the model behaves around
                    a selected data instance.
                  </p>

                </div>

              </div>

            </div>

          </div>

        )}

      </div>

      {/* Model Inspector */}
      {selected && (
        <div className="bg-white border border-slate-200 rounded-2xl shadow-sm p-5">

          <div className="flex items-center gap-2 mb-4">
            <SlidersHorizontal size={20} className="text-indigo-600" />

            <h2 className="text-lg font-semibold text-slate-800">
              Model Inspector
            </h2>
          </div>

          <div className="flex flex-wrap gap-2 mb-6">
            {results.map((model) => (
              <button
                key={model.algorithm}
                onClick={() => setSelectedModel(model.algorithm)}
                className={`px-4 py-2 rounded-xl text-sm border transition ${
                  selectedModel === model.algorithm
                    ? 'bg-indigo-600 text-white border-indigo-600'
                    : 'bg-white text-slate-600 border-slate-200 hover:bg-slate-50'
                }`}
              >
                {model.algorithm}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-2 md:grid-cols-5 gap-4">

            {metricKeys.map((key) => (
              <div key={key} className="bg-slate-50 rounded-xl p-4">

                <p className="text-sm text-slate-500">
                  {metricLabels[key]}
                </p>

                <p className="text-xl font-bold text-slate-800 mt-2">
                  {(selected[key] * 100).toFixed(2)}%
                </p>

              </div>
            ))}

          </div>

        </div>
      )}

      {/* Confusion Matrix */}
      {selected && (
        <div className="bg-white border border-slate-200 rounded-2xl shadow-sm p-5">

          <h2 className="text-lg font-semibold text-slate-800 mb-2">
            Confusion Matrix — {selected.algorithm}
          </h2>

          <p className="text-sm text-slate-500 mb-4">
            Rows represent actual classes and columns represent predicted classes.
          </p>

          <div className="overflow-x-auto">
            <table className="w-full text-center border-separate border-spacing-2">

              <thead>
                <tr>
                  <th className="p-2 text-xs text-slate-500">
                    Actual / Predicted
                  </th>

                  {data.classes.map((className) => (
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
                {selected.confusion_matrix.map((row, rowIndex) => (
                  <tr key={rowIndex}>

                    <th className="p-2 text-sm text-slate-700">
                      {data.classes[rowIndex]}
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
                        {value}
                      </td>
                    ))}

                  </tr>
                ))}
              </tbody>

            </table>
          </div>

          <p className="text-xs text-slate-400 mt-3">
            Diagonal cells indicate correctly classified records.
          </p>

        </div>
      )}

      {/* Explanation */}
      <div className="bg-white border border-slate-200 rounded-2xl shadow-sm p-5">

        <h2 className="font-semibold text-slate-800 mb-3">
          Ensemble Learning Explained
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">

          <div>
            <p className="font-medium text-slate-700">
              Random Forest
            </p>
            <p className="text-slate-500 mt-1">
              Combines predictions from multiple decision trees
              trained using randomized samples and features.
            </p>
          </div>

          <div>
            <p className="font-medium text-slate-700">
              Gradient Boosting
            </p>
            <p className="text-slate-500 mt-1">
              Builds sequential trees that progressively improve
              the ensemble by learning from previous errors.
            </p>
          </div>

          <div>
            <p className="font-medium text-slate-700">
              Extra Trees
            </p>
            <p className="text-slate-500 mt-1">
              Uses randomized split selection across trees
              to create a diverse ensemble.
            </p>
          </div>

          <div>
            <p className="font-medium text-slate-700">
              Voting Classifier
            </p>
            <p className="text-slate-500 mt-1">
              Combines probability predictions from multiple
              estimators to produce a final class prediction.
            </p>
          </div>

        </div>

      </div>

      {/* Disclaimer */}
      <div className="bg-amber-50 border border-amber-200 rounded-xl p-4">

        <p className="text-sm text-amber-800">
          <strong>Research Disclaimer:</strong> {data.disclaimer}
        </p>

      </div>

    </div>
  )
}
