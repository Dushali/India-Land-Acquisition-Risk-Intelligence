import BatchAnalysis from './BatchAnalysis'
import PipelineLab from './PipelineLab'
import CrossValidationLab from './CrossValidationLab'
import TimeSeriesLab from './TimeSeriesLab'
import EnsembleLab from './EnsembleLab'
import HyperparameterTuning from './HyperparameterTuning'
import RegressionLab from './RegressionLab'
import ClassificationLab from './ClassificationLab'
import DataLab from './DataLab'
import Analytics from './Analytics'
import RiskPrediction from './RiskPrediction'
import StateExplorer from './StateExplorer'
import { useEffect, useState } from 'react'
import {
  LayoutDashboard, Map, BrainCircuit, ChartColumn, Upload, Menu, Bell,
  Search, ArrowUpRight, AlertTriangle, Clock, FolderKanban, ShieldCheck,
  LoaderCircle, TrendingUp, ChevronDown, 
} from 'lucide-react'
import { getDashboard } from './api'

function App() {
  const [activePage, setActivePage] = useState('Overview')
  const [openGroup, setOpenGroup] = useState('')
  const [dashboard, setDashboard] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    getDashboard()
      .then((res) => setDashboard(res.data))
      .catch(() => setError('Unable to connect to the backend API'))
      .finally(() => setLoading(false))
  }, [])

  const navItems = [
  { label: 'Overview', icon: LayoutDashboard, type: 'page' },
  { label: 'State Explorer', icon: Map, type: 'page' },

  {
    label: 'Prediction',
    icon: BrainCircuit,
    type: 'group',
    items: ['Risk Prediction', 'Batch Analysis'],
  },

  {
    label: 'Data & Analytics',
    icon: ChartColumn,
    type: 'group',
    items: ['Analytics', 'Data Lab'],
  },

  {
  label: 'Machine Learning Labs',
  icon: BrainCircuit,
  type: 'group',
  items: [
    'Classification Lab',
    'Regression Lab',
    'Ensemble & Explainability',
    'Hyperparameter Tuning Lab',
    'Time Series Lab',
    'Cross Validation Lab',
    'Pipeline Completion Lab',
    ],
  },
]

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-50">
        <LoaderCircle className="animate-spin text-blue-600" size={35} />
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-800 flex">
      <aside className="hidden lg:flex w-64 min-h-screen bg-[#0f172a] text-white flex-col fixed left-0 top-0">
        <div className="p-6 border-b border-slate-700">
          <div className="flex items-center gap-3">
            <div className="bg-blue-600 p-2 rounded-xl">
              <ShieldCheck size={24} />
            </div>
            <div>
              <h1 className="font-bold text-lg">LandIntel</h1>
              <p className="text-xs text-slate-400">Risk Intelligence</p>
            </div>
          </div>
        </div>

        <div className="px-5 pt-8 pb-3 text-xs uppercase tracking-wider text-slate-500 font-semibold">
          Workspace
        </div>

        <nav className="px-3 space-y-2">
          {navItems.map((item) => {
  const Icon = item.icon

  if (item.type === 'page') {
  return (
    <button
      key={item.label}
      onClick={() => {
        setActivePage(item.label)
        setOpenGroup('')
      }}
      className={`w-full flex items-center gap-3 px-4 py-3 rounded-xl text-sm transition ${
        activePage === item.label
          ? 'bg-blue-600 text-white shadow-lg shadow-blue-900/30'
          : 'text-slate-400 hover:bg-slate-800 hover:text-white'
      }`}
    >
      <Icon size={19} />
      {item.label}
    </button>
  )
}

  const isOpen = openGroup === item.label
  const isGroupActive = item.items.includes(activePage)

  return (
    <div key={item.label}>
      <button
        onClick={() =>
          setOpenGroup(isOpen ? '' : item.label)
        }
        className={`w-full flex items-center justify-between px-4 py-3 rounded-xl text-sm transition ${
          isGroupActive
            ? 'text-white bg-slate-800'
            : 'text-slate-400 hover:bg-slate-800 hover:text-white'
        }`}
      >
        <span className="flex items-center gap-3">
          <Icon size={19} />
          {item.label}
        </span>

        <ChevronDown
          size={16}
          className={`transition-transform ${
            isOpen ? 'rotate-180' : ''
          }`}
        />
      </button>

      {isOpen && (
        <div className="ml-5 mt-2 space-y-1 border-l border-slate-700 pl-3">
          {item.items.map((page) => (
            <button
              key={page}
              onClick={() => setActivePage(page)}
              className={`w-full text-left px-3 py-2.5 rounded-lg text-sm transition ${
                activePage === page
                  ? 'bg-blue-600 text-white'
                  : 'text-slate-400 hover:text-white hover:bg-slate-800'
              }`}
            >
              {page}
            </button>
          ))}
        </div>
      )}
    </div>
  )
})}
        </nav>

        <div className="mt-auto p-5">
          <div className="rounded-2xl bg-slate-800 p-4">
            <div className="flex items-center gap-2 text-blue-400 mb-2">
              <BrainCircuit size={18} />
              <span className="text-sm font-semibold">ML Engine</span>
            </div>
            <p className="text-xs text-slate-400 leading-5">
              Machine learning models are loaded and ready to analyze simulated project data.
            </p>
            <div className="flex items-center gap-2 mt-3 text-xs text-green-400">
              <span className="h-2 w-2 bg-green-400 rounded-full" />
              Models Active
            </div>
          </div>
        </div>
      </aside>

      <main className="flex-1 lg:ml-64 min-w-0">
        <header className="bg-white border-b border-slate-200 px-5 lg:px-8 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Menu className="lg:hidden" size={22} />
            <div>
              <p className="text-xs text-slate-400">Workspace / {activePage}</p>
              <h2 className="font-semibold text-lg">{activePage}</h2>
            </div>
          </div>

          <div className="flex items-center gap-4">
            <div className="hidden md:flex items-center bg-slate-100 rounded-xl px-3 py-2 gap-2">
              <Search size={17} className="text-slate-400" />
              <input
                placeholder="Search projects..."
                className="bg-transparent outline-none text-sm w-40"
              />
            </div>

            <button className="p-2 rounded-xl hover:bg-slate-100 relative" aria-label="Notifications">
              <Bell size={20} />
              <span className="absolute top-1 right-1 w-2 h-2 bg-red-500 rounded-full" />
            </button>

            <div className="w-9 h-9 bg-blue-100 text-blue-700 rounded-full flex items-center justify-center font-semibold text-sm">
              LA
            </div>
          </div>
        </header>

        {activePage === 'State Explorer' ? (
          <div className="p-5 lg:p-8">
            <StateExplorer />
          </div>
        ) : activePage === 'Risk Prediction' ? (
          <div className="p-5 lg:p-8">
            <RiskPrediction />
          </div>
        ) : activePage === 'Batch Analysis' ? (
          <div className="p-5 lg:p-8">
            <BatchAnalysis />
          </div>
        ) : activePage === 'Data Lab' ? (
          <div className="p-5 lg:p-8">
            <DataLab />
          </div>
        ) : activePage === 'Classification Lab' ? (
          <div className="p-5 lg:p-8">
            <ClassificationLab />
          </div>
        ): activePage === 'Regression Lab' ? (
          <div className="p-5 lg:p-8">
            <RegressionLab />
          </div>
        ) : activePage === 'Ensemble & Explainability' ? (
          <div className="p-5 lg:p-8">
            <EnsembleLab />
          </div>
        ) : activePage === 'Hyperparameter Tuning Lab' ? (
          <div className="p-5 lg:p-8">
            <HyperparameterTuning />
          </div>
        ) : activePage === 'Time Series Lab' ? (
          <div className="p-5 lg:p-8">
            <TimeSeriesLab />
          </div>
        ) : activePage === 'Cross Validation Lab' ? (
          <div className="p-5 lg:p-8">
            <CrossValidationLab />
          </div>
        ) : activePage === 'Pipeline Completion Lab' ? (
          <div className="p-5 lg:p-8">
            <PipelineLab />
          </div>
        ) : activePage === 'Overview' ? (
          <div className="p-5 lg:p-8">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-8">
              <div>
                <h1 className="text-2xl font-bold tracking-tight">
                  India Land Acquisition Intelligence
                </h1>
                <p className="text-slate-500 text-sm mt-1">
                  Monitor simulated acquisition delays and project risk across regions.
                </p>
              </div>

              <div className="flex items-center gap-2 text-sm bg-white border border-slate-200 px-4 py-2 rounded-xl">
                <span className="w-2 h-2 bg-green-500 rounded-full" />
                System Operational
              </div>
            </div>

            {error && (
              <div className="bg-red-50 border border-red-200 text-red-700 p-4 rounded-xl mb-6">
                {error}
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5 mb-8">
              <StatCard
                title="Total Projects"
                value={dashboard?.total_projects?.toLocaleString('en-IN')}
                icon={FolderKanban}
                color="blue"
                subtitle="Simulated dataset"
              />
              <StatCard
                title="High Risk Projects"
                value={dashboard?.risk_counts?.High?.toLocaleString('en-IN')}
                icon={AlertTriangle}
                color="red"
                subtitle="Relative risk classification"
              />
              <StatCard
                title="Average Delay"
                value={`${dashboard?.average_delay_days ?? '—'} days`}
                icon={Clock}
                color="amber"
                subtitle="Estimated dataset average"
              />
              <StatCard
                title="Procedural Delay"
                value={`${dashboard?.average_procedural_delay_days ?? '—'} days`}
                icon={ChartColumn}
                color="purple"
                subtitle="Average recorded input"
              />
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-3 gap-5 mb-8">
              {[
                { label: 'Low Risk', value: dashboard?.risk_counts?.Low, color: 'green' },
                { label: 'Medium Risk', value: dashboard?.risk_counts?.Medium, color: 'amber' },
                { label: 'High Risk', value: dashboard?.risk_counts?.High, color: 'red' },
              ].map((risk) => {
                const riskStyles = {
                  green: 'bg-green-50 text-green-600',
                  amber: 'bg-amber-50 text-amber-600',
                  red: 'bg-red-50 text-red-600',
                }

                return (
                  <div key={risk.label} className="bg-white border border-slate-200 rounded-2xl p-6">
                    <div className="flex items-center justify-between">
                      <p className="text-slate-500 text-sm">{risk.label}</p>
                      <span className={`${riskStyles[risk.color]} px-3 py-1 rounded-full text-xs font-medium`}>
                        Risk Category
                      </span>
                    </div>
                    <h3 className="text-3xl font-bold mt-3">
                      {risk.value?.toLocaleString('en-IN') ?? '—'}
                    </h3>
                    <p className="text-xs text-slate-400 mt-2">
                      Projects classified in this category
                    </p>
                  </div>
                )
              })}
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
              <div className="bg-white border border-slate-200 rounded-2xl p-6">
                <div className="flex items-center justify-between mb-5">
                  <div>
                    <h3 className="font-semibold text-lg">Project Distribution</h3>
                    <p className="text-sm text-slate-400 mt-1">Projects across states</p>
                  </div>
                  <Map className="text-blue-600" size={22} />
                </div>

                {dashboard?.state_counts && (
                  <div className="space-y-4">
                    {Object.entries(dashboard.state_counts)
                      .sort((a, b) => b[1] - a[1])
                      .slice(0, 6)
                      .map(([state, count]) => {
                        const percentage = (count / dashboard.total_projects) * 100

                        return (
                          <div key={state}>
                            <div className="flex justify-between text-sm mb-2">
                              <span className="text-slate-600">{state}</span>
                              <span className="font-medium">{count}</span>
                            </div>
                            <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
                              <div
                                className="bg-blue-500 h-full rounded-full"
                                style={{ width: `${percentage}%` }}
                              />
                            </div>
                          </div>
                        )
                      })}
                  </div>
                )}
              </div>

              <div className="bg-white border border-slate-200 rounded-2xl p-6">
                <div className="flex items-center justify-between mb-5">
                  <div>
                    <h3 className="font-semibold text-lg">Project Types</h3>
                    <p className="text-sm text-slate-400 mt-1">Acquisition purpose breakdown</p>
                  </div>
                  <ChartColumn className="text-purple-600" size={22} />
                </div>

                {dashboard?.project_type_counts && (
                  <div className="space-y-4">
                    {Object.entries(dashboard.project_type_counts).map(([type, count]) => {
                      const percentage = (count / dashboard.total_projects) * 100

                      return (
                        <div key={type}>
                          <div className="flex justify-between text-sm mb-2">
                            <span className="text-slate-600">{type}</span>
                            <span className="font-medium">{count}</span>
                          </div>
                          <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
                            <div
                              className="bg-purple-500 h-full rounded-full"
                              style={{ width: `${percentage}%` }}
                            />
                          </div>
                        </div>
                      )
                    })}
                  </div>
                )}
              </div>
            </div>

            <div className="mt-8 bg-amber-50 border border-amber-200 rounded-xl p-4 flex gap-3">
              <AlertTriangle className="text-amber-600 shrink-0" size={20} />
              <p className="text-xs leading-5 text-amber-800">
                This project uses synthetic data and simulated relationships.
                Risk classifications and delay estimates are not validated against
                real government records and should not be used for actual decisions.
              </p>
            </div>

            <footer className="text-center text-xs text-slate-400 py-8">
              India Land Acquisition Risk Intelligence System · Academic Prototype
            </footer>
          </div>
        ) : activePage === 'Analytics' ? (
          <div className="p-5 lg:p-8">
            <Analytics />
          </div>
        ) : (
          <div className="p-5 lg:p-8">
            <div className="bg-white border border-slate-200 rounded-2xl p-8">
              <h1 className="text-xl font-bold">{activePage}</h1>
              <p className="text-slate-500 mt-2">
                This section is coming next. We're building it step by step.
              </p>
            </div>
          </div>
        )}
      </main>
    </div>
  )
}

function DatabaseIcon(props) {
  return <FolderKanban {...props} />
}

function StatCard({ title, value, icon: Icon, color, subtitle }) {
  const colors = {
    blue: 'bg-blue-50 text-blue-600',
    red: 'bg-red-50 text-red-600',
    amber: 'bg-amber-50 text-amber-600',
    purple: 'bg-purple-50 text-purple-600',
  }

  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 hover:shadow-md transition-shadow">
      <div className="flex justify-between items-start">
        <div>
          <p className="text-sm text-slate-500">{title}</p>
          <h3 className="text-2xl font-bold mt-2">{value ?? '—'}</h3>
        </div>
        <div className={`p-3 rounded-xl ${colors[color]}`}>
          <Icon size={22} />
        </div>
      </div>
      <div className="flex items-center gap-1 text-xs text-slate-400 mt-4">
        <ArrowUpRight size={14} />
        {subtitle}
      </div>
    </div>
  )
}

export default App
