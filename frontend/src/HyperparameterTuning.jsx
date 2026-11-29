
import { useEffect, useState } from 'react'
import API from './api'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend
} from 'recharts'
import { RefreshCw, SlidersHorizontal, Award, Target, Layers } from 'lucide-react'

export default function HyperparameterTuning() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    API.get('/hyperparameter-tuning')
      .then((res) => setData(res.data))
      .catch((err) => setError(err.response?.data?.error || 'Unable to load tuning results.'))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center p-20">
        <RefreshCw className="animate-spin text-indigo-600" />
        <span className="ml-3 text-slate-500">Tuning models...</span>
      </div>
    )
  }

  if (error) return <div className="p-6 text-red-600">{error}</div>

  const results = data.results || []
  const best = results.reduce((a, b) => a.test_f1_score > b.test_f1_score ? a : b)

  const chartData = results.map((item) => ({
    algorithm: item.algorithm,
    'CV F1 Score': item.best_cv_score,
    'Test F1 Score': item.test_f1_score
  }))

  return (
    <div className="space-y-6">

      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-slate-800">
          Hyperparameter Tuning Lab
        </h1>
        <p className="text-slate-500 mt-1">
          Optimize model parameters using GridSearchCV and RandomizedSearchCV.
        </p>
      </div>

      {/* Overview Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">

        <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
          <div className="flex justify-between">
            <div>
              <p className="text-sm text-slate-500">Search Methods</p>
              <h3 className="text-2xl font-bold text-slate-800 mt-2">
                {results.length}
              </h3>
            </div>
            <div className="bg-indigo-50 text-indigo-600 p-3 rounded-xl">
              <SlidersHorizontal size={22} />
            </div>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
          <div className="flex justify-between">
            <div>
              <p className="text-sm text-slate-500">CV Folds</p>
              <h3 className="text-2xl font-bold text-slate-800 mt-2">
                {data.cv_folds}
              </h3>
            </div>
            <div className="bg-blue-50 text-blue-600 p-3 rounded-xl">
              <Layers size={22} />
            </div>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
          <div className="flex justify-between">
            <div>
              <p className="text-sm text-slate-500">Best Test F1</p>
              <h3 className="text-2xl font-bold text-slate-800 mt-2">
                {(best.test_f1_score * 100).toFixed(2)}%
              </h3>
              <p className="text-xs text-slate-400 mt-1">{best.algorithm}</p>
            </div>
            <div className="bg-amber-50 text-amber-600 p-3 rounded-xl">
              <Award size={22} />
            </div>
          </div>
        </div>

      </div>

      {/* Model Comparison */}
      <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
        <h2 className="text-lg font-semibold text-slate-800 mb-2">
          Cross-Validation vs Test Performance
        </h2>
        <p className="text-sm text-slate-500 mb-5">
          Comparison of best cross-validation F1 and holdout test F1.
        </p>

        <div className="h-[350px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 20, left: 10, bottom: 10 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="algorithm" />
              <YAxis domain={[0, 1]} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
              <Tooltip formatter={(v) => `${(v * 100).toFixed(2)}%`} />
              <Legend />
              <Bar dataKey="CV F1 Score" fill="#6ed1ef" radius={[6, 6, 0, 0]} />
              <Bar dataKey="Test F1 Score" fill="#fb87c9" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Detailed Results */}
      {results.map((item, index) => (
        <div key={item.algorithm} className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">

          <div className="flex flex-col sm:flex-row sm:justify-between sm:items-center gap-3 mb-5">
            <div>
              <h2 className="text-lg font-semibold text-slate-800">
                {item.algorithm}
              </h2>
              <p className="text-sm text-slate-500 mt-1">
                {item.search_method}
              </p>
            </div>

            {index === 0 && (
              <div className="bg-indigo-50 text-indigo-700 px-3 py-2 rounded-lg text-sm font-medium">
                {item.search_method}
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-5">
            <div className="bg-slate-50 rounded-xl p-4">
              <p className="text-sm text-slate-500">Best CV Weighted F1</p>
              <h3 className="text-xl font-bold text-slate-800 mt-1">
                {(item.best_cv_score * 100).toFixed(2)}%
              </h3>
            </div>

            <div className="bg-slate-50 rounded-xl p-4">
              <p className="text-sm text-slate-500">Holdout Test F1</p>
              <h3 className="text-xl font-bold text-slate-800 mt-1">
                {(item.test_f1_score * 100).toFixed(2)}%
              </h3>
            </div>
          </div>

          <h3 className="font-medium text-slate-700 mb-3">
            Best Parameters
          </h3>

          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="bg-slate-50 text-slate-600">
                  <th className="p-3 text-left">Parameter</th>
                  <th className="p-3 text-left">Optimal Value</th>
                </tr>
              </thead>

              <tbody>
                {Object.entries(item.best_params).map(([key, value]) => (
                  <tr key={key} className="border-t border-slate-100">
                    <td className="p-3 font-medium text-slate-700 break-all">
                      {key.replace('classifier__', '')}
                    </td>
                    <td className="p-3 text-slate-600 break-all">
                      {value === null ? 'None' : String(value)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ))}

      {/* Dataset Information */}
      <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
        <h2 className="text-lg font-semibold text-slate-800 mb-4">
          Tuning Configuration
        </h2>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-slate-50 p-4 rounded-xl">
            <p className="text-sm text-slate-500">Training Samples</p>
            <p className="text-lg font-bold text-slate-800">{data.train_size}</p>
          </div>

          <div className="bg-slate-50 p-4 rounded-xl">
            <p className="text-sm text-slate-500">Test Samples</p>
            <p className="text-lg font-bold text-slate-800">{data.test_size}</p>
          </div>

          <div className="bg-slate-50 p-4 rounded-xl">
            <p className="text-sm text-slate-500">CV Folds</p>
            <p className="text-lg font-bold text-slate-800">{data.cv_folds}</p>
          </div>

          <div className="bg-slate-50 p-4 rounded-xl">
            <p className="text-sm text-slate-500">Scoring</p>
            <p className="text-lg font-bold text-slate-800">{data.scoring}</p>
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
