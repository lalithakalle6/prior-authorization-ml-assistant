import { render, screen } from '@testing-library/react';
import App from './App';

test('renders loading state before valid values arrive', () => {
  render(<App />);
  const loadingElement = screen.getByText(/loading form/i);
  expect(loadingElement).toBeInTheDocument();
});
