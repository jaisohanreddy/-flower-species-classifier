import { createBrowserRouter } from 'react-router'
import { RootLayout } from '@/components/layout/RootLayout'
import { HomePage } from '@/pages/HomePage'
import { NotFoundPage } from '@/pages/NotFoundPage'
import { PageLoading } from '@/pages/PageLoading'
import { RouteErrorPage } from '@/pages/RouteErrorPage'

/**
 * Route table. The pathless child route carries the error boundary, so
 * errors render inside the site layout with the header and footer intact.
 * Content-heavy pages load as separate chunks; the router waits for a chunk
 * before committing the navigation, so section links still land correctly.
 */
export const router = createBrowserRouter([
  {
    path: '/',
    element: <RootLayout />,
    children: [
      {
        errorElement: <RouteErrorPage />,
        children: [
          { index: true, element: <HomePage /> },
          { path: 'research', lazy: () => import('@/pages/ResearchPage').then((m) => ({ Component: m.ResearchPage })), hydrateFallbackElement: <PageLoading /> },
          { path: 'models', lazy: () => import('@/pages/ModelsPage').then((m) => ({ Component: m.ModelsPage })), hydrateFallbackElement: <PageLoading /> },
          { path: 'demo', lazy: () => import('@/pages/DemoPage').then((m) => ({ Component: m.DemoPage })), hydrateFallbackElement: <PageLoading /> },
          { path: '*', element: <NotFoundPage /> },
        ],
      },
    ],
  },
])
