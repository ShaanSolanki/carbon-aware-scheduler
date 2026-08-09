import { createBrowserRouter, RouterProvider } from 'react-router-dom'

import { ErrorBoundary } from './components/ErrorBoundary'
import { Layout } from './components/Layout'
import { Forecast } from './routes/Forecast'
import { LiveSignal } from './routes/LiveSignal'
import { Placeholder } from './routes/Placeholder'
import { Queue } from './routes/Queue'
import { Savings } from './routes/Savings'
import { Timeline } from './routes/Timeline'

/** The five views of RESULTS-CONTRACT §3, built in T5.5. `Placeholder` survives only as
 *  the catch-all, where an unrecognised URL still lands on the shell rather than a blank
 *  page. */
const router = createBrowserRouter([
  {
    path: '/',
    element: <Layout />,
    children: [
      { index: true, element: <LiveSignal /> },
      { path: 'forecast', element: <Forecast /> },
      { path: 'queue', element: <Queue /> },
      { path: 'timeline', element: <Timeline /> },
      { path: 'savings', element: <Savings /> },
      { path: '*', element: <Placeholder view="Not found" task="" /> },
    ],
  },
])

export function App() {
  return (
    <ErrorBoundary>
      <RouterProvider router={router} />
    </ErrorBoundary>
  )
}
