
import { useEffect, useState } from 'react'
import { getMetrics, getFeatureImportance } from './api'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts'
import {
  ChartColumn, BrainCircuit, Target, Activity, LoaderCircle, AlertTriangle,
} from 'lucide-react'

function Analytics() {
  const [metrics, setMetrics] = useState(null)
  const [features, setFeatures] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    Promise.all([getMetrics(), getFeatureImportance()])
      .then(([metricRes, featureRes]) => {
        setMetrics(metricRes.data)

        const raw = featureRes.data
        const featureData = Array.isArray(raw)
          ? raw
          : raw?.features || raw?.feature_importance || raw?.data || []

        setFeatures(
          featureData.map((item) => ({
            name: item.feature || item.name || item.feature_name,
            importance: Number(item.importance ?? item.value ?? item.score ?? 0),
          }))
        )
      })
      .catch(() => setError('Unable to load analytics data. Check your backend.'))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="flex justify-center items-center py-24">
        <LoaderCircle className="animate-spin text-blue-600" size={35} />
      </div>
    )
  }

  const classifier =
    metrics?.accuracy ??
    metrics?.classification_accuracy ??
    metrics?.classifier_accuracy

  const mae = metrics?.mae ?? metrics?.regression_mae
  const rmse = metrics?.rmse ?? metrics?.regression_rmse
  const r2 = metrics?.r2 ?? metrics?.r_squared ?? metrics?.regression_r2

  const cards = [
    {
      title: 'Model Accuracy',
      value: classifier !== undefined
        ? `${(Number(classifier) <= 1 ? Number(classifier) * 100 : Number(classifier)).toFixed(2)}%`
        : 'N/A',
      subtitle: 'Risk classification',
      icon: Target,
      color: 'blue',
    },
    {
      title: 'Mean Absolute Error',
      value: mae !== undefined ? `${Number(mae).toFixed(2)} days` : 'N/A',
      subtitle: 'Average prediction error',
      icon: Activity,
      color: 'amber',
    },
    {
      title: 'Root Mean Squared Error',
      value: rmse !== undefined ? `${Number(rmse).toFixed(2)} days` : 'N/A',
      subtitle: 'Regression error',
      icon: ChartColumn,
      color: 'purple',
    },
    {
      title: 'R² Score',
      value: r2 !== undefined ? Number(r2).toFixed(4) : 'N/A',
      subtitle: 'Regression performance',
      icon: BrainCircuit,
      color: 'green',
    },
  ]

  const styles = {
    blue: 'bg-blue-50 text-blue-600',
    amber: 'bg-amber-50 text-amber-600',
    purple: 'bg-purple-50 text-purple-600',
    green: 'bg-green-50 text-green-600',
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-800">
          Model Analytics
        </h1>
        <p className="text-sm text-slate-500 mt-2">
          Performance metrics and feature analysis of the ML models.
        </p>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 p-4 rounded-xl">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        {cards.map((card) => {
          const Icon = card.icon
          return (
            <div
              key={card.title}
              className="bg-white border border-slate-200 rounded-2xl p-5"
            >
              <div className="flex justify-between items-start">
                <div>
                  <p className="text-sm text-slate-500">{card.title}</p>
                  <h3 className="text-2xl font-bold mt-3">{card.value}</h3>
                </div>
                <div className={`p-3 rounded-xl ${styles[card.color]}`}>
                  <Icon size={22} />
                </div>
              </div>
              <p className="text-xs text-slate-400 mt-4">{card.subtitle}</p>
            </div>
          )
        })}
      </div>

      <div className="bg-white border border-slate-200 rounded-2xl p-6">
        <div className="mb-6">
          <h2 className="font-semibold text-lg">Feature Importance</h2>
          <p className="text-sm text-slate-400 mt-1">
            Factors contributing to the model predictions
          </p>
        </div>

        {features.length > 0 ? (
          <ResponsiveContainer width="100%" height={400}>
            <BarChart
              data={features}
              layout="vertical"
              margin={{ left: 20, right: 30 }}
            >
              <CartesianGrid strokeDasharray="3 3" horizontal={false} />
              <XAxis type="number" />
              <YAxis
                dataKey="name"
                type="category"
                width={150}
                tick={{ fontSize: 12 }}
              />
              <Tooltip />
              <Bar
                dataKey="importance"
                fill="#2563eb"
                radius={[0, 5, 5, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        ) : (
          <p className="text-slate-400 text-sm py-10 text-center">
            No feature importance data available.
          </p>
        )}
      </div>

      <div className="bg-white border border-slate-200 rounded-2xl p-6">
        <h2 className="font-semibold text-lg mb-4">Understanding the Metrics</h2>

        <div className="space-y-4 text-sm text-slate-600">
          <div>
            <p className="font-medium text-slate-800">Accuracy</p>
            <p className="mt-1">
              Measures the proportion of risk classifications that match the
              test labels.
            </p>
          </div>

          <div>
            <p className="font-medium text-slate-800">MAE</p>
            <p className="mt-1">
              Measures the average absolute difference between predicted and
              actual delay days. Lower values indicate less error.
            </p>
          </div>

          <div>
            <p className="font-medium text-slate-800">RMSE</p>
            <p className="mt-1">
              Penalizes larger prediction errors more heavily than MAE.
            </p>
          </div>

          <div>
            <p className="font-medium text-slate-800">R² Score</p>
            <p className="mt-1">
              Indicates how much variation in the target delay values is
              explained by the regression model.
            </p>
          </div>
        </div>
      </div>

      <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 flex gap-3">
        <AlertTriangle className="text-amber-600 shrink-0" size={20} />
        <p className="text-xs leading-5 text-amber-800">
          These metrics and feature importance values are based on synthetic
          data and are not validated against official government records.
          They should not be interpreted as real-world model performance.
        </p>
      </div>
    </div>
  )
}

export default Analytics
