
import { useEffect, useMemo, useState } from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend, LineChart, Line
} from 'recharts'
import {
  RefreshCw, BrainCircuit, Layers3, Target, Activity,
  Award, ShieldCheck, ChartColumn, Info
} from 'lucide-react'

const API_URL = 'https://land-acquisition-risk-intelligence-india.onrender.com/api/cross-validation'

export default function CrossValidationLab() {

  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selectedValidation, setSelectedValidation] =
    useState('Stratified K-Fold')
  const [selectedModel, setSelectedModel] =
    useState('Logistic Regression')

  const fetchData = async () => {
    try {
      setLoading(true)
      setError('')

      const response = await fetch(API_URL)

      if (!response.ok) {
        throw new Error('Failed to fetch cross-validation results')
      }

      const result = await response.json()

      if (result.error) {
        throw new Error(result.error)
      }

      setData(result)

    } catch (err) {
      setError(err.message || 'Unable to connect to backend')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchData()
  }, [])

  const results = data?.results || []

  const selectedResult = useMemo(() => {
    return results.find(
      item =>
        item.validation === selectedValidation &&
        item.model === selectedModel
    )
  }, [results, selectedValidation, selectedModel])

  const comparisonData = useMemo(() => {
    return results.map(item => ({
      name: `${item.validation} - ${item.model}`,
      accuracy: item.accuracy * 100,
      precision: item.precision * 100,
      recall: item.recall * 100,
      f1: item.f1 * 100,
      accuracyStd: item.accuracy_std * 100,
      f1Std: item.f1_std * 100
    }))
  }, [results])

  const foldData = useMemo(() => {
    return selectedResult?.folds?.map(fold => ({
      fold: `Fold ${fold.fold}`,
      accuracy: fold.accuracy * 100,
      precision: fold.precision * 100,
      recall: fold.recall * 100,
      f1: fold.f1 * 100
    })) || []
  }, [selectedResult])

  const bestResult = useMemo(() => {
    if (!results.length) return null

    return [...results].sort((a, b) => b.f1 - a.f1)[0]
  }, [results])

  const avgMetrics = useMemo(() => {
    if (!results.length) return null

    return {
      accuracy: results.reduce((sum, r) => sum + r.accuracy, 0) / results.length,
      f1: results.reduce((sum, r) => sum + r.f1, 0) / results.length
    }
  }, [results])

  if (loading) {
    return (
      <div className="min-h-[400px] flex flex-col items-center justify-center text-slate-400">
        <RefreshCw className="animate-spin mb-4" size={32} />
        <p>Running cross-validation experiments...</p>
        <p className="text-sm mt-2">
          Evaluating models across multiple folds
        </p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="p-6 rounded-2xl border border-red-500/30 bg-red-500/5">
        <h1 className="text-2xl md:text-3xl font-bold text-slate-900">
  Cross Validation Lab
</h1>

        <p className="text-slate-400 mb-4">{error}</p>

        <button
          onClick={fetchData}
          className="px-4 py-2 rounded-xl bg-blue-600 hover:bg-blue-700 text-white"
        >
          Retry
        </button>
      </div>
    )
  }

  if (!data || !results.length) {
    return (
      <div className="p-6 text-slate-400">
        No cross-validation results available.
      </div>
    )
  }

  const metricCards = [
    {
      title: 'Dataset Size',
      value: data.dataset_size.toLocaleString(),
      sub: 'Records evaluated',
      icon: Layers3
    },
    {
      title: 'Features',
      value: data.features,
      sub: 'Input variables',
      icon: BrainCircuit
    },
    {
      title: 'Cross Validation Folds',
      value: data.fold_count,
      sub: 'Per experiment',
      icon: Activity
    },
    {
      title: 'Experiments',
      value: results.length,
      sub: 'Model × validation combinations',
      icon: ChartColumn
    }
  ]

  const formatPercent = value =>
    `${(value * 100).toFixed(2)}%`

  const chartTooltipStyle = {
    backgroundColor: '#0f172a',
    border: '1px solid #334155',
    borderRadius: '12px',
    color: '#f1f5f9'
  }

  return (
    <div className="space-y-6 text-slate-200">

      {/* Header */}

      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">

        <div>
          <div className="flex items-center gap-3 mb-2">
            <div className="p-3 rounded-2xl bg-indigo-500/10 border border-indigo-500/20">
              <ShieldCheck className="text-indigo-400" size={26} />
            </div>

            <div>
              <h1 className="text-2xl md:text-3xl font-bold text-black">
                Cross Validation Lab
              </h1>

              <p className="text-slate-400 text-sm mt-1">
                Evaluate model reliability across multiple training and validation splits
              </p>
            </div>
          </div>
        </div>

        <button
          onClick={fetchData}
          className="flex items-center justify-center gap-2 px-4 py-3 rounded-xl bg-indigo-600 hover:bg-indigo-700 transition text-white"
        >
          <RefreshCw size={17} />
          Run Again
        </button>

      </div>

      {/* KPI Cards */}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">

        {metricCards.map((card, index) => {
          const Icon = card.icon

          return (
            <div
              key={index}
              className="rounded-2xl border border-slate-700/70 bg-slate-900/70 p-5"
            >
              <div className="flex justify-between items-start">

                <div>
                  <p className="text-sm text-slate-400">
                    {card.title}
                  </p>

                  <h2 className="text-2xl font-bold text-white mt-2">
                    {card.value}
                  </h2>

                  <p className="text-xs text-slate-500 mt-2">
                    {card.sub}
                  </p>
                </div>

                <div className="p-3 rounded-xl bg-indigo-500/10">
                  <Icon className="text-indigo-400" size={22} />
                </div>

              </div>
            </div>
          )
        })}

      </div>

      {/* Best Model */}

      {bestResult && (

        <div className="rounded-2xl border border-emerald-200 bg-emerald-50 p-5">

          <div className="flex items-start gap-3">

            <Award className="text-emerald-400 mt-1" size={24} />

            <div className="flex-1">

              <h3 className="font-semibold text-emerald-400">
                Best Performing Combination
              </h3>

              <p className="text-slate-900 text-lg font-bold mt-2">
  {bestResult.model}
</p>

              <p className="text-slate-400 text-sm">
                {bestResult.validation}
              </p>

              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-4">

                <div>
                  <p className="text-xs text-slate-400">Accuracy</p>
                  <p className="text-xl font-bold text-black">
                    {formatPercent(bestResult.accuracy)}
                  </p>
                </div>

                <div>
                  <p className="text-xs text-slate-400">Precision</p>
                  <p className="text-xl font-bold text-black">
                    {formatPercent(bestResult.precision)}
                  </p>
                </div>

                <div>
                  <p className="text-xs text-slate-400">Recall</p>
                  <p className="text-xl font-bold text-black">
                    {formatPercent(bestResult.recall)}
                  </p>
                </div>

                <div>
                  <p className="text-xs text-slate-400">F1 Score</p>
                  <p className="text-xl font-bold text-black">
                    {formatPercent(bestResult.f1)}
                  </p>
                </div>

              </div>

            </div>

          </div>

        </div>

      )}

      {/* Model Comparison */}

      <div className="rounded-2xl border border-slate-700/70 bg-slate-900/70 p-5">

        <div className="mb-5">

          <h2 className="text-lg font-bold text-white">
            Model Performance Comparison
          </h2>

          <p className="text-sm text-slate-400 mt-1">
            Comparison of accuracy, precision, recall and F1 across all experiments
          </p>

        </div>

        <div className="h-[380px]">

          <ResponsiveContainer width="100%" height="100%">

            <BarChart
              data={comparisonData}
              margin={{ top: 20, right: 20, left: 0, bottom: 65 }}
            >

              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />

              <XAxis
                dataKey="name"
                stroke="#94a3b8"
                angle={-20}
                textAnchor="end"
                interval={0}
                height={90}
                tick={{ fill: '#cbd5e1', fontSize: 11 }}
              />

              <YAxis
                domain={[0, 100]}
                stroke="#94a3b8"
                tick={{ fill: '#cbd5e1' }}
              />

              <Tooltip
                contentStyle={chartTooltipStyle}
                formatter={(value) => `${Number(value).toFixed(2)}%`}
              />

              <Legend />

              <Bar dataKey="accuracy" name="Accuracy" fill="#818cf8" radius={[4, 4, 0, 0]} />

              <Bar dataKey="precision" name="Precision" fill="#38bdf8" radius={[4, 4, 0, 0]} />

              <Bar dataKey="recall" name="Recall" fill="#34d399" radius={[4, 4, 0, 0]} />

              <Bar dataKey="f1" name="F1 Score" fill="#fbbf24" radius={[4, 4, 0, 0]} />

            </BarChart>

          </ResponsiveContainer>

        </div>

      </div>

      {/* Validation Comparison */}

      <div className="rounded-2xl border border-slate-700/70 bg-slate-900/70 p-5">

        <h2 className="text-lg font-bold text-white">
          Validation Strategy Comparison
        </h2>

        <p className="text-sm text-slate-400 mt-1 mb-5">
          Compare K-Fold and Stratified K-Fold across models
        </p>

        <div className="h-[330px]">

          <ResponsiveContainer width="100%" height="100%">

            <BarChart
              data={results.map(item => ({
                name: `${item.model} (${item.validation})`,
                accuracy: item.accuracy * 100,
                f1: item.f1 * 100
              }))}
              margin={{ top: 15, right: 20, left: 0, bottom: 65 }}
            >

              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />

              <XAxis
                dataKey="name"
                stroke="#94a3b8"
                angle={-20}
                textAnchor="end"
                interval={0}
                height={90}
                tick={{ fill: '#cbd5e1', fontSize: 11 }}
              />

              <YAxis
                domain={[0, 100]}
                stroke="#94a3b8"
                tick={{ fill: '#cbd5e1' }}
              />

              <Tooltip
                contentStyle={chartTooltipStyle}
                formatter={(value) => `${Number(value).toFixed(2)}%`}
              />

              <Legend />

              <Bar dataKey="accuracy" name="Accuracy" fill="#a78bfa" radius={[4, 4, 0, 0]} />

              <Bar dataKey="f1" name="F1 Score" fill="#2dd4bf" radius={[4, 4, 0, 0]} />

            </BarChart>

          </ResponsiveContainer>

        </div>

      </div>

      {/* Stability Analysis */}

      <div className="rounded-2xl border border-slate-700/70 bg-slate-900/70 p-5">

        <h2 className="text-lg font-bold text-white">
          Model Stability Analysis
        </h2>

        <p className="text-sm text-slate-400 mt-1 mb-5">
          Standard deviation of accuracy and F1 score across folds
        </p>

        <div className="h-[320px]">

          <ResponsiveContainer width="100%" height="100%">

            <BarChart
              data={results.map(item => ({
                name: `${item.model} (${item.validation})`,
                accuracyStd: item.accuracy_std * 100,
                f1Std: item.f1_std * 100
              }))}
              margin={{ top: 20, right: 20, left: 0, bottom: 65 }}
            >

              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />

              <XAxis
                dataKey="name"
                stroke="#94a3b8"
                angle={-20}
                textAnchor="end"
                interval={0}
                height={90}
                tick={{ fill: '#cbd5e1', fontSize: 11 }}
              />

              <YAxis
                stroke="#94a3b8"
                tick={{ fill: '#cbd5e1' }}
              />

              <Tooltip
                contentStyle={chartTooltipStyle}
                formatter={(value) => `${Number(value).toFixed(3)}%`}
              />

              <Legend />

              <Bar dataKey="accuracyStd" name="Accuracy Std" fill="#fb923c" radius={[4, 4, 0, 0]} />

              <Bar dataKey="f1Std" name="F1 Std" fill="#f472b6" radius={[4, 4, 0, 0]} />

            </BarChart>

          </ResponsiveContainer>

        </div>

        <p className="text-xs text-slate-500 mt-3">
          Lower standard deviation generally indicates more consistent performance across folds.
        </p>

      </div>

      {/* Fold Selector */}

      <div className="rounded-2xl border border-slate-700/70 bg-slate-900/70 p-5">

        <h2 className="text-lg font-bold text-white">
          Fold-Level Analysis
        </h2>

        <p className="text-sm text-slate-400 mt-1 mb-5">
          Inspect individual fold results for a selected experiment
        </p>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-6">

          <div>

            <label className="text-sm text-slate-400 mb-2 block">
              Validation Method
            </label>

            <select
              value={selectedValidation}
              onChange={e => setSelectedValidation(e.target.value)}
              className="w-full bg-slate-800 border border-slate-700 rounded-xl p-3 text-white"
            >

              {data.methods.map(method => (
                <option key={method} value={method}>
                  {method}
                </option>
              ))}

            </select>

          </div>

          <div>

            <label className="text-sm text-slate-400 mb-2 block">
              Model
            </label>

            <select
              value={selectedModel}
              onChange={e => setSelectedModel(e.target.value)}
              className="w-full bg-slate-800 border border-slate-700 rounded-xl p-3 text-white"
            >

              {data.models.map(model => (
                <option key={model} value={model}>
                  {model}
                </option>
              ))}

            </select>

          </div>

        </div>

        {selectedResult && (

          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">

            {[
              { label: 'Accuracy', value: selectedResult.accuracy },
              { label: 'Precision', value: selectedResult.precision },
              { label: 'Recall', value: selectedResult.recall },
              { label: 'F1 Score', value: selectedResult.f1 }
            ].map((metric, i) => (

              <div
                key={i}
                className="p-4 rounded-xl bg-slate-800/80 border border-slate-700"
              >

                <p className="text-sm text-slate-400">
                  {metric.label}
                </p>

                <p className="text-xl font-bold text-white mt-2">
                  {formatPercent(metric.value)}
                </p>

              </div>

            ))}

          </div>

        )}

        <div className="h-[350px]">

          <ResponsiveContainer width="100%" height="100%">

            <LineChart
              data={foldData}
              margin={{ top: 20, right: 20, left: 0, bottom: 10 }}
            >

              <CartesianGrid strokeDasharray="3 3" stroke="#334155" />

              <XAxis
                dataKey="fold"
                stroke="#94a3b8"
                tick={{ fill: '#cbd5e1' }}
              />

              <YAxis
                domain={[0, 100]}
                stroke="#94a3b8"
                tick={{ fill: '#cbd5e1' }}
              />

              <Tooltip
                contentStyle={chartTooltipStyle}
                formatter={(value) => `${Number(value).toFixed(2)}%`}
              />

              <Legend />

              <Line
                type="monotone"
                dataKey="accuracy"
                name="Accuracy"
                stroke="#818cf8"
                strokeWidth={3}
                dot={{ r: 5 }}
              />

              <Line
                type="monotone"
                dataKey="precision"
                name="Precision"
                stroke="#38bdf8"
                strokeWidth={2}
                dot={{ r: 4 }}
              />

              <Line
                type="monotone"
                dataKey="recall"
                name="Recall"
                stroke="#34d399"
                strokeWidth={2}
                dot={{ r: 4 }}
              />

              <Line
                type="monotone"
                dataKey="f1"
                name="F1 Score"
                stroke="#fbbf24"
                strokeWidth={3}
                dot={{ r: 5 }}
              />

            </LineChart>

          </ResponsiveContainer>

        </div>

      </div>

      {/* Fold Table */}

      <div className="rounded-2xl border border-slate-700/70 bg-slate-900/70 p-5">

        <h2 className="text-lg font-bold text-white mb-4">
          Detailed Fold Results
        </h2>

        <div className="overflow-x-auto">

          <table className="w-full text-sm text-left">

            <thead className="text-slate-400 border-b border-slate-700">

              <tr>
                <th className="py-3 px-4">Fold</th>
                <th className="py-3 px-4">Accuracy</th>
                <th className="py-3 px-4">Precision</th>
                <th className="py-3 px-4">Recall</th>
                <th className="py-3 px-4">F1 Score</th>
              </tr>

            </thead>

            <tbody>

              {selectedResult?.folds?.map(fold => (

                <tr
                  key={fold.fold}
                  className="border-b border-slate-800 hover:bg-slate-800/50"
                >

                  <td className="py-3 px-4 font-medium text-white">
                    Fold {fold.fold}
                  </td>

                  <td className="py-3 px-4">
                    {formatPercent(fold.accuracy)}
                  </td>

                  <td className="py-3 px-4">
                    {formatPercent(fold.precision)}
                  </td>

                  <td className="py-3 px-4">
                    {formatPercent(fold.recall)}
                  </td>

                  <td className="py-3 px-4 text-amber-400 font-medium">
                    {formatPercent(fold.f1)}
                  </td>

                </tr>

              ))}

            </tbody>

          </table>

        </div>

      </div>

      {/* Summary */}

      <div className="rounded-2xl border border-slate-700/70 bg-slate-900/70 p-5">

        <div className="flex items-center gap-2 mb-4">

          <Info className="text-blue-400" size={20} />

          <h2 className="text-lg font-bold text-white">
            Cross Validation Insights
          </h2>

        </div>

        <div className="space-y-3 text-sm text-slate-300">

          <p>
            <span className="font-semibold text-white">
              Best experiment:
            </span>{' '}
            {bestResult?.model} using {bestResult?.validation},
            achieving {formatPercent(bestResult?.accuracy)} accuracy
            and {formatPercent(bestResult?.f1)} F1 score.
          </p>

          <p>
            <span className="font-semibold text-white">
              Dataset:
            </span>{' '}
            {data.dataset_size.toLocaleString()} synthetic records
            evaluated using {data.fold_count}-fold cross-validation.
          </p>

          <p>
            <span className="font-semibold text-white">
              Validation:
            </span>{' '}
            Stratified K-Fold attempts to maintain class proportions
            in each fold, making it useful when evaluating classification
            models with class imbalance.
          </p>

          <p>
            <span className="font-semibold text-white">
              Stability:
            </span>{' '}
            Standard deviation measures how much the evaluation metrics
            vary across folds. Lower variation generally indicates
            more consistent results.
          </p>

        </div>

      </div>

      {/* Disclaimer */}

      <div className="p-4 rounded-xl bg-slate-800/50 border border-slate-700">

        <p className="text-xs text-slate-400 leading-relaxed">
          {data.disclaimer}
          {' '}These experiments measure performance on the available
          synthetic dataset and should not be interpreted as real-world
          land acquisition delay predictions.
        </p>

      </div>

    </div>
  )
}
