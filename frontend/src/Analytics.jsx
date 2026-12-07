
import { useEffect, useState } from 'react'
import { getMetrics, getFeatureImportance } from './api'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer
} from 'recharts'
import { Activity, Target, ShieldCheck, Award, TrendingUp } from 'lucide-react'

const Analytics = () => {
  const [metrics, setMetrics] = useState(null)
  const [features, setFeatures] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    const loadAnalytics = async () => {
      try {
        const [metricsRes, featuresRes] = await Promise.all([
          getMetrics(),
          getFeatureImportance()
        ])

        setMetrics(metricsRes.data)

        const featureData = featuresRes.data?.feature_importance ||
          featuresRes.data?.features ||
          featuresRes.data || []

        setFeatures(
          Array.isArray(featureData)
            ? featureData
                .map(item => ({
                  ffeature: item.feature
                  .replace(/^num__/, '')
                  .replace(/^cat__/, '')
                  .replaceAll('_', ' ')
                  .replace(/\b\w/g, char => char.toUpperCase()),
                  importance: Number(item.importance)
                }))
                .sort((a, b) => b.importance - a.importance)
                .slice(0, 10)
            : []
        )
      } catch (err) {
        setError('Unable to load analytics. Please check the backend connection.')
      } finally {
        setLoading(false)
      }
    }

    loadAnalytics()
  }, [])

  const report = metrics?.classification_report || {}
  const weighted = report['weighted avg'] || report['weighted_avg'] || {}

  const accuracy = Number(
  metrics?.classification_accuracy ??
  metrics?.accuracy ??
  metrics?.test_accuracy ??
  0
  )
  const precision = Number(metrics?.precision ?? weighted.precision ?? 0)
  const recall = Number(metrics?.recall ?? weighted.recall ?? 0)
  const f1 = Number(metrics?.f1_score ?? metrics?.f1 ?? weighted['f1-score'] ?? weighted.f1_score ?? 0)

  const formatPercent = value =>
    `${(value <= 1 ? value * 100 : value).toFixed(2)}%`

  const cards = [
    { title: 'Accuracy', value: accuracy, icon: Target },
    { title: 'Precision', value: precision, icon: ShieldCheck },
    { title: 'Recall', value: recall, icon: Activity },
    { title: 'F1 Score', value: f1, icon: Award }
  ]

  if (loading) {
    return <div className="p-8 text-center text-slate-500">Loading analytics...</div>
  }

  if (error) {
    return <div className="p-8 text-center text-red-600">{error}</div>
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-800">Analytics</h1>
        <p className="mt-1 text-sm text-slate-500">
          Classification performance and important prediction features
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {cards.map(({ title, value, icon: Icon }) => (
          <div
            key={title}
            className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
          >
            <div className="flex items-center justify-between">
              <p className="text-sm font-medium text-slate-500">{title}</p>
              <Icon size={20} className="text-blue-600" />
            </div>
            <p className="mt-3 text-3xl font-bold text-slate-800">
              {formatPercent(value)}
            </p>
          </div>
        ))}
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="mb-5 flex items-center gap-2">
          <TrendingUp className="text-blue-600" size={21} />
          <h2 className="text-lg font-semibold text-slate-800">
            Feature Importance
          </h2>
        </div>

        {features.length > 0 ? (
          <ResponsiveContainer width="100%" height={350}>
            <BarChart
              data={features}
              layout="vertical"
              margin={{ top: 5, right: 25, left: 35, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" horizontal={false} />
              <XAxis type="number" />
              <YAxis
                type="category"
                dataKey="feature"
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
          <p className="py-8 text-center text-slate-500">
            Feature importance data unavailable.
          </p>
        )}
      </div>

      <p className="text-xs text-slate-500">
        Note: Model evaluation is based on a synthetically generated dataset.
        Results are for academic demonstration purposes.
      </p>
    </div>
  )
}

export default Analytics
