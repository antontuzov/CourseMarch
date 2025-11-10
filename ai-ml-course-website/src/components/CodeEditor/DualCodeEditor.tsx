import React, { useState } from 'react';
import CodeExecutionService from '../../services/codeExecution';

interface DualCodeEditorProps {
  javascriptCode: string;
  pythonCode: string;
  exercise?: string;
}

const DualCodeEditor: React.FC<DualCodeEditorProps> = ({ 
  javascriptCode = '', 
  pythonCode = '', 
  exercise 
}) => {
  const [jsCode, setJsCode] = useState<string>(javascriptCode);
  const [pyCode, setPyCode] = useState<string>(pythonCode);
  const [activeTab, setActiveTab] = useState<'javascript' | 'python'>('javascript');
  const [executionResult, setExecutionResult] = useState<{ result: any; error?: string } | null>(null);
  const [isExecuting, setIsExecuting] = useState<boolean>(false);

  const codeExecutionService = new CodeExecutionService();

  const executeCode = async () => {
    setIsExecuting(true);
    setExecutionResult(null);
    
    try {
      if (activeTab === 'javascript') {
        const result = await codeExecutionService.executeJavaScript(jsCode);
        setExecutionResult(result);
      } else {
        const result = await codeExecutionService.executePython(pyCode);
        setExecutionResult(result);
      }
    } catch (error: any) {
      setExecutionResult({ result: null, error: error.message });
    } finally {
      setIsExecuting(false);
    }
  };

  return (
    <div className="bg-white rounded-lg shadow-md overflow-hidden">
      <div className="border-b border-gray-200">
        <div className="flex">
          <button
            className={`px-4 py-2 font-medium text-sm ${
              activeTab === 'javascript'
                ? 'text-blue-600 border-b-2 border-blue-600'
                : 'text-gray-500 hover:text-gray-700'
            }`}
            onClick={() => setActiveTab('javascript')}
          >
            JavaScript
          </button>
          <button
            className={`px-4 py-2 font-medium text-sm ${
              activeTab === 'python'
                ? 'text-blue-600 border-b-2 border-blue-600'
                : 'text-gray-500 hover:text-gray-700'
            }`}
            onClick={() => setActiveTab('python')}
          >
            Python
          </button>
        </div>
      </div>

      <div className="p-4">
        {exercise && (
          <div className="mb-4 p-3 bg-blue-50 rounded-lg">
            <h3 className="font-semibold text-blue-800">Exercise: {exercise}</h3>
          </div>
        )}

        {activeTab === 'javascript' ? (
          <textarea
            value={jsCode}
            onChange={(e) => setJsCode(e.target.value)}
            className="w-full h-64 font-mono text-sm p-3 border border-gray-300 rounded-lg"
            placeholder="Write your JavaScript code here..."
          />
        ) : (
          <textarea
            value={pyCode}
            onChange={(e) => setPyCode(e.target.value)}
            className="w-full h-64 font-mono text-sm p-3 border border-gray-300 rounded-lg"
            placeholder="Write your Python code here..."
          />
        )}

        <div className="mt-4 flex justify-between items-center">
          <button
            onClick={executeCode}
            disabled={isExecuting}
            className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50"
          >
            {isExecuting ? 'Executing...' : 'Run Code'}
          </button>
          
          <div className="text-sm text-gray-500">
            Language: {activeTab === 'javascript' ? 'JavaScript' : 'Python'}
          </div>
        </div>

        {executionResult && (
          <div className="mt-4 p-3 rounded-lg bg-gray-50">
            <h4 className="font-semibold mb-2">Execution Result:</h4>
            {executionResult.error ? (
              <div className="text-red-600 font-mono text-sm whitespace-pre-wrap">
                Error: {executionResult.error}
              </div>
            ) : (
              <div className="text-green-600 font-mono text-sm whitespace-pre-wrap">
                {typeof executionResult.result === 'string' 
                  ? executionResult.result 
                  : JSON.stringify(executionResult.result, null, 2)}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default DualCodeEditor;