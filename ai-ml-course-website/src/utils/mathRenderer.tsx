import React from 'react';

interface MathRendererProps {
  formula: string;
}

const MathRenderer: React.FC<MathRendererProps> = ({ formula }) => {
  // In a real implementation, this would integrate with MathJax or KaTeX
  // For now, we'll just render the formula as text
  return (
    <span className="font-math bg-gray-100 p-1 rounded">
      {formula}
    </span>
  );
};

export default MathRenderer;