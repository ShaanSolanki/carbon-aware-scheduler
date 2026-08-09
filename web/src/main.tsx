import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

import { App } from './App'
import './index.css'

const container = document.getElementById('root')
// Throwing rather than `!`: if the mount point is missing the page is broken in a way no
// amount of downstream code can recover from, and a named error beats a null-deref.
if (!container) throw new Error('#root is missing from index.html')

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
