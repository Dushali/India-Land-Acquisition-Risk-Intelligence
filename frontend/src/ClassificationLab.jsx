
import { useEffect, useState } from 'react'
import API from './api'
import {
  BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend
} from 'recharts'
import { RefreshCw, BrainCircuit, Award, Activity, Target } from 'lucide-react'

const metricKeys = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']

const metricLabels = {
  accuracy: 'Accuracy',
  precision: 'Precision',
  recall: 'Recall',
  f1_score: 'F1 Score',
  roc_auc: 'ROC-AUC'
}

function MetricCard({ title, value, icon: Icon }) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
      <div className="flex justify-between items-start">
        <div>
          <p className="text-sm text-slate-500">{title}</p>
          <h3 className="text-2xl font-bold mt-2 text-slate-800">
            {(value * 100).toFixed(2)}%
          </h3>
        </div>
        <div className="bg-indigo-50 text-indigo-600 p-3 rounded-xl">
          <Icon size={22} />
        </div>
      </div>
    </div>
  )
}

export default function ClassificationLab() {
  const [data, setData] = useState(null)
  const [selected, setSelected] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    API.get('/classification-lab')
      .then((res) => {
        setData(res.data)
        if (res.data.results?.length) {
          setSelected(res.data.results[0].algorithm)
        }
      })
      .catch(() => setError('Unable to load Classification Lab. Check the backend server.'))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center p-20">
        <RefreshCw className="animate-spin text-indigo-600" />
        <span className="ml-3 text-slate-500">Training and evaluating models...</span>
      </div>
    )
  }

  if (error) {
    return <div className="p-6 text-red-600">{error}</div>
  }

  const results = data.results || []
  const selectedModel = results.find((model) => model.algorithm === selected)
  const chartData = results.map((model) => ({
    algorithm: model.algorithm,
    Accuracy: model.accuracy,
    Precision: model.precision,
    Recall: model.recall,
    'F1 Score': model.f1_score,
    'ROC-AUC': model.roc_auc
  }))

  const bestModel = results[0]

  return (
    <div className="space-y-6">

      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-slate-800">Classification Lab</h1>
        <p className="text-slate-500 mt-1">
          Train, evaluate and compare supervised classification algorithms.
        </p>
      </div>

      {/* Dataset split */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <MetricCard
  title="Training Split"
  value={data.train_size / (data.train_size + data.test_size)}
  icon={BrainCircuit}
/>

<MetricCard
  title="Testing Split"
  value={data.test_size / (data.train_size + data.test_size)}
  icon={Target}
/>
        <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
          <p className="text-sm text-slate-500">Best F1 Score</p>
          <h3 className="text-2xl font-bold mt-2 text-slate-800">
            {(bestModel.f1_score * 100).toFixed(2)}%
          </h3>
          <p className="text-xs text-slate-400 mt-1">{bestModel.algorithm}</p>
        </div>
      </div>

      


{/* Model Performance Comparison */}
<div className="bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">

  <div className="p-6 border-b border-slate-100">
    <div className="flex flex-col sm:flex-row sm:justify-between sm:items-center gap-4">
      <div>
        <h2 className="text-xl font-semibold text-slate-800">
          Algorithm Performance Comparison
        </h2>
        <p className="text-sm text-slate-500 mt-1">
          Multi-metric benchmark of classification models
        </p>
      </div>

      <div className="flex items-center gap-2 text-xs text-slate-500 bg-slate-50 border border-slate-200 rounded-lg px-3 py-2">
        <Activity size={15} className="text-indigo-500" />
        <span>Model Benchmark</span>
      </div>
    </div>
  </div>

  <div className="p-5 md:p-7">
    <div className="h-[430px]">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
            layout="vertical"
            data={chartData}
            margin={{ top: 15, right: 15, left: 0, bottom: 10 }}
            barGap={4}
            barCategoryGap="22%"
        >
          <CartesianGrid
            stroke="#e2e8f0"
            strokeDasharray="3 6"
            vertical={true}
            horizontal={false}
          />

          <XAxis
            type="number"
            domain={[0, 1]}
            tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
            axisLine={false}
            tickLine={false}
            tick={{ fill: '#94a3b8', fontSize: 12 }}
            ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
          />

          <YAxis
            type="category"
            dataKey="algorithm"
            width={125}
            axisLine={false}
            tickLine={false}
            tick={{ fill: '#475569', fontSize: 12 }}
          />

          <Tooltip
            cursor={{ fill: '#f8fafc' }}
            formatter={(value, name) => [
              `${(value * 100).toFixed(2)}%`,
              name
            ]}
            contentStyle={{
              background: '#ffffff',
              border: '1px solid #e2e8f0',
              borderRadius: '14px',
              padding: '12px',
              boxShadow: '0 10px 30px rgba(15,23,42,0.08)'
            }}
            labelStyle={{
              color: '#1e293b',
              fontWeight: 600,
              marginBottom: 6
            }}
          />

          <Legend
            verticalAlign="bottom"
            iconType="circle"
            iconSize={8}
            wrapperStyle={{
              paddingTop: 25,
              fontSize: 12
            }}
          />

          <Bar
            dataKey="Accuracy"
            fill="#6366f1"
            radius={[0, 5, 5, 0]}
            barSize={12}
          />

          <Bar
            dataKey="Precision"
            fill="#1123be"
            radius={[0, 5, 5, 0]}
            barSize={12}
          />

          <Bar
            dataKey="Recall"
            fill="#8a92bb"
            radius={[0, 5, 5, 0]}
            barSize={12}
          />

          <Bar
            dataKey="F1 Score"
            fill="#0f766e"
            radius={[0, 5, 5, 0]}
            barSize={12}
          />

          <Bar
            dataKey="ROC-AUC"
            fill="#68e8d9"
            radius={[0, 5, 5, 0]}
            barSize={12}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  </div>

  <div className="px-6 py-4 bg-slate-50/80 border-t border-slate-100">
    <p className="text-xs text-slate-500">
      <span className="font-medium text-slate-700">Interpretation:</span>
      Higher scores indicate better performance. Models are evaluated
      using weighted classification metrics and ROC-AUC.
    </p>
  </div>
</div>


      <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm overflow-x-auto">
        <h2 className="text-lg font-semibold text-slate-800 mb-4">
          Evaluation Results
        </h2>

        <table className="min-w-full text-sm">
          <thead>
            <tr className="bg-slate-50 text-slate-600">
              <th className="p-3 text-left">Algorithm</th>
              {metricKeys.map((key) => (
                <th key={key} className="p-3 text-right">
                  {metricLabels[key]}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {results.map((model, index) => (
              <tr
                key={model.algorithm}
                onClick={() => setSelected(model.algorithm)}
                className={`border-t cursor-pointer hover:bg-indigo-50 ${
                  selected === model.algorithm ? 'bg-indigo-50' : ''
                }`}
              >
                <td className="p-3 font-medium text-slate-700">
                  {index === 0 && <Award size={15} className="inline mr-2 text-amber-500" />}
                  {model.algorithm}
                </td>

                {metricKeys.map((key) => (
                  <td key={key} className="p-3 text-right">
                    {(model[key] * 100).toFixed(2)}%
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>

        <p className="text-xs text-slate-400 mt-3">
          Click an algorithm row to inspect its confusion matrix below.
        </p>
      </div>

      {/* Selected model */}
      {selectedModel && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">

          {/* Selected model metrics */}
          <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
            <h2 className="text-lg font-semibold text-slate-800">
              {selectedModel.algorithm}
            </h2>
            <p className="text-sm text-slate-500 mt-1 mb-5">
              Detailed evaluation metrics
            </p>

            <div className="grid grid-cols-2 gap-4">
              {metricKeys.map((key) => (
                <div key={key} className="bg-slate-50 p-4 rounded-xl">
                  <p className="text-sm text-slate-500">{metricLabels[key]}</p>
                  <h3 className="text-xl font-bold text-slate-800 mt-1">
                    {(selectedModel[key] * 100).toFixed(2)}%
                  </h3>
                </div>
              ))}
            </div>
          </div>

          {/* Confusion matrix */}
          <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
            <h2 className="text-lg font-semibold text-slate-800 mb-2">
              Confusion Matrix
            </h2>
            <p className="text-sm text-slate-500 mb-4">
              Rows represent actual classes; columns represent predicted classes.
            </p>

            <div className="overflow-x-auto">
              <table className="w-full text-center border-separate border-spacing-2">
                <thead>
                  <tr>
                    <th className="p-2 text-xs text-slate-500">Actual / Predicted</th>
                    {data.classes.map((className) => (
                      <th key={className} className="p-2 text-sm text-slate-700">
                        {className}
                      </th>
                    ))}
                  </tr>
                </thead>

                <tbody>
                  {selectedModel.confusion_matrix.map((row, rowIndex) => (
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
              Diagonal cells show correctly classified records.
            </p>
          </div>
        </div>
      )}
            {/* ROC Curve */}
      {selectedModel && selectedModel.roc_curves && (
        <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
          <h2 className="text-lg font-semibold text-slate-800 mb-2">
            Multiclass ROC Curve
          </h2>

          <p className="text-sm text-slate-500 mb-5">
            One-vs-Rest ROC curves for Low, Medium and High acquisition delay risk.
          </p>

          <div className="h-[400px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={[
                  ...selectedModel.roc_curves.Low.fpr.map((fpr, i) => ({
                    Low: selectedModel.roc_curves.Low.tpr[i],
                    fpr
                  })),
                  ...selectedModel.roc_curves.Medium.fpr.map((fpr, i) => ({
                    Medium: selectedModel.roc_curves.Medium.tpr[i],
                    fpr
                  })),
                  ...selectedModel.roc_curves.High.fpr.map((fpr, i) => ({
                    High: selectedModel.roc_curves.High.tpr[i],
                    fpr
                  }))
                ]}
                margin={{ top: 10, right: 20, left: 10, bottom: 10 }}
              >
                <CartesianGrid strokeDasharray="3 3" />

                <XAxis
                  type="number"
                  dataKey="fpr"
                  domain={[0, 1]}
                  tickFormatter={(v) => v.toFixed(1)}
                  label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -5 }}
                />

                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tickFormatter={(v) => v.toFixed(1)}
                  label={{
                    value: 'True Positive Rate',
                    angle: -90,
                    position: 'insideLeft'
                  }}
                />

                <Tooltip
                  formatter={(value) => Number(value).toFixed(3)}
                />

                <Legend />

                <Line
                  type="monotone"
                  dataKey="Low"
                  stroke="#2563eb"
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />

                <Line
                  type="monotone"
                  dataKey="Medium"
                  stroke="#16a34a"
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />

                <Line
                  type="monotone"
                  dataKey="High"
                  stroke="#ea580c"
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <p className="text-xs text-slate-500 mt-3">
            Curves closer to the top-left indicate better class discrimination.
            Each curve evaluates one risk category against the remaining categories.
          </p>
        </div>
      )}
              {/* Classification Report */}
      {selectedModel && selectedModel.classification_report && (
        <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm overflow-x-auto">
          <h2 className="text-lg font-semibold text-slate-800 mb-2">
            Classification Report
          </h2>

          <p className="text-sm text-slate-500 mb-4">
            Per-class precision, recall, F1-score and support for the selected model.
          </p>

          <table className="w-full text-sm text-left">
            <thead>
              <tr className="bg-slate-50 text-slate-600">
                <th className="p-3">Class</th>
                <th className="p-3 text-right">Precision</th>
                <th className="p-3 text-right">Recall</th>
                <th className="p-3 text-right">F1-Score</th>
                <th className="p-3 text-right">Support</th>
              </tr>
            </thead>

            <tbody>
              {['Low', 'Medium', 'High', 'macro avg', 'weighted avg'].map((label) => {
                const row = selectedModel.classification_report[label]

                return (
                  <tr key={label} className="border-t border-slate-100">
                    <td className="p-3 font-medium text-slate-700">{label}</td>
                    <td className="p-3 text-right">{row.precision?.toFixed(3)}</td>
                    <td className="p-3 text-right">{row.recall?.toFixed(3)}</td>
                    <td className="p-3 text-right">{row['f1-score']?.toFixed(3)}</td>
                    <td className="p-3 text-right">{row.support}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
      {/* Explanation */}
      <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
        <h2 className="font-semibold text-slate-800 mb-3">Evaluation Metrics Explained</h2>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
          <div>
            <p className="font-medium text-slate-700">Accuracy</p>
            <p className="text-slate-500 mt-1">
              Proportion of all predictions that were correct.
            </p>
          </div>
          <div>
            <p className="font-medium text-slate-700">Precision</p>
            <p className="text-slate-500 mt-1">
              How many predicted class assignments were correct, using a weighted average.
            </p>
          </div>
          <div>
            <p className="font-medium text-slate-700">Recall</p>
            <p className="text-slate-500 mt-1">
              How many actual records were correctly identified, using a weighted average.
            </p>
          </div>
          <div>
            <p className="font-medium text-slate-700">F1 Score</p>
            <p className="text-slate-500 mt-1">
              Harmonic mean of precision and recall.
            </p>
          </div>
          <div>
            <p className="font-medium text-slate-700">ROC-AUC</p>
            <p className="text-slate-500 mt-1">
              Weighted one-vs-rest area under the ROC curve for the three classes.
            </p>
          </div>
        </div>
      </div>

      {/* Disclaimer */}
      <div className="bg-amber-50 border border-amber-200 rounded-xl p-4">
        <p className="text-sm text-amber-800">
          <strong>Research Disclaimer:</strong> {data.disclaimer}
          {' '}These results use a fixed train/test split and are not real-world validation.
        </p>
      </div>

    </div>
  )
}
