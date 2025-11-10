import React, { useState } from 'react';
import { useParams } from 'react-router-dom';
import useProgressTracking from '../../hooks/useProgressTracking';

interface QuizQuestion {
  id: string;
  question: string;
  options: string[];
  correctAnswer: number;
  explanation: string;
}

const Quiz: React.FC = () => {
  const { weekNumber } = useParams<{ weekNumber: string }>();
  const week = weekNumber ? parseInt(weekNumber) : 1;
  
  const { recordAssessmentScore } = useProgressTracking();
  
  const [currentQuestion, setCurrentQuestion] = useState(0);
  const [selectedAnswer, setSelectedAnswer] = useState<number | null>(null);
  const [showExplanation, setShowExplanation] = useState(false);
  const [score, setScore] = useState(0);
  const [quizCompleted, setQuizCompleted] = useState(false);

  // Sample quiz questions based on week content
  const quizQuestions: QuizQuestion[] = [
    {
      id: `quiz-${week}-1`,
      question: "What is the primary purpose of gradient descent in machine learning?",
      options: [
        "To increase the complexity of the model",
        "To minimize the cost function",
        "To maximize the number of features",
        "To reduce the size of the dataset"
      ],
      correctAnswer: 1,
      explanation: "Gradient descent is an optimization algorithm used to minimize the cost function by iteratively adjusting the model parameters in the direction of the steepest descent."
    },
    {
      id: `quiz-${week}-2`,
      question: "Which of the following is NOT a type of gradient descent?",
      options: [
        "Batch Gradient Descent",
        "Stochastic Gradient Descent",
        "Mini-batch Gradient Descent",
        "Maximum Gradient Descent"
      ],
      correctAnswer: 3,
      explanation: "The three main types of gradient descent are Batch, Stochastic, and Mini-batch. Maximum Gradient Descent is not a recognized variant."
    },
    {
      id: `quiz-${week}-3`,
      question: "What does the learning rate control in gradient descent?",
      options: [
        "The number of iterations",
        "The size of the dataset",
        "The step size at each iteration",
        "The number of features"
      ],
      correctAnswer: 2,
      explanation: "The learning rate controls the step size at each iteration while moving toward a minimum of the cost function. A larger learning rate means larger steps, while a smaller learning rate means smaller steps."
    }
  ];

  const currentQuizQuestion = quizQuestions[currentQuestion];

  const handleAnswerSelect = (answerIndex: number) => {
    setSelectedAnswer(answerIndex);
  };

  const handleNextQuestion = () => {
    if (selectedAnswer === currentQuizQuestion.correctAnswer) {
      setScore(score + 1);
    }
    
    setShowExplanation(true);
  };

  const handleContinue = () => {
    if (currentQuestion < quizQuestions.length - 1) {
      setCurrentQuestion(currentQuestion + 1);
      setSelectedAnswer(null);
      setShowExplanation(false);
    } else {
      // Quiz completed
      const finalScore = selectedAnswer === currentQuizQuestion.correctAnswer ? score + 1 : score;
      const percentageScore = Math.round((finalScore / quizQuestions.length) * 100);
      
      // Record the score
      recordAssessmentScore(`quiz-${week}`, percentageScore);
      
      setQuizCompleted(true);
    }
  };

  const restartQuiz = () => {
    setCurrentQuestion(0);
    setSelectedAnswer(null);
    setShowExplanation(false);
    setScore(0);
    setQuizCompleted(false);
  };

  if (quizCompleted) {
    const finalScore = selectedAnswer === currentQuizQuestion.correctAnswer ? score + 1 : score;
    const percentageScore = Math.round((finalScore / quizQuestions.length) * 100);
    
    return (
      <div className="bg-white rounded-lg shadow-md p-6">
        <h2 className="text-2xl font-bold text-gray-800 mb-6">Quiz Results</h2>
        <div className="text-center">
          <div className="text-5xl font-bold text-blue-600 mb-4">{percentageScore}%</div>
          <p className="text-lg text-gray-700 mb-2">
            You scored {finalScore} out of {quizQuestions.length} questions correctly.
          </p>
          <p className="text-gray-600 mb-6">
            {percentageScore >= 80 
              ? "Great job! You have a strong understanding of the material." 
              : percentageScore >= 60 
                ? "Good effort! Review the material to improve your understanding." 
                : "Keep studying! Review the material and try again."}
          </p>
          <button
            onClick={restartQuiz}
            className="bg-blue-600 text-white px-6 py-2 rounded-lg hover:bg-blue-700 transition-colors duration-200"
          >
            Retake Quiz
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-white rounded-lg shadow-md p-6">
      <h2 className="text-2xl font-bold text-gray-800 mb-6">Week {week} Quiz</h2>
      
      <div className="mb-6">
        <div className="flex justify-between items-center mb-2">
          <span className="text-sm font-medium text-gray-700">
            Question {currentQuestion + 1} of {quizQuestions.length}
          </span>
          <span className="text-sm font-medium text-gray-700">
            Score: {score}/{quizQuestions.length}
          </span>
        </div>
        <div className="w-full bg-gray-200 rounded-full h-2">
          <div 
            className="bg-blue-600 h-2 rounded-full" 
            style={{ width: `${((currentQuestion + 1) / quizQuestions.length) * 100}%` }}
          ></div>
        </div>
      </div>
      
      <div className="mb-6">
        <h3 className="text-xl font-semibold text-gray-800 mb-4">
          {currentQuizQuestion.question}
        </h3>
        
        <div className="space-y-3">
          {currentQuizQuestion.options.map((option, index) => (
            <div 
              key={index}
              className={`p-4 rounded-lg border cursor-pointer transition-colors duration-200 ${
                selectedAnswer === index
                  ? showExplanation
                    ? index === currentQuizQuestion.correctAnswer
                      ? 'border-green-500 bg-green-50'
                      : 'border-red-500 bg-red-50'
                    : 'border-blue-500 bg-blue-50'
                  : 'border-gray-200 hover:bg-gray-50'
              }`}
              onClick={() => !showExplanation && handleAnswerSelect(index)}
            >
              <div className="flex items-center">
                <div className={`w-6 h-6 rounded-full border flex items-center justify-center mr-3 ${
                  selectedAnswer === index
                    ? showExplanation
                      ? index === currentQuizQuestion.correctAnswer
                        ? 'border-green-500 bg-green-500 text-white'
                        : 'border-red-500 bg-red-500 text-white'
                      : 'border-blue-500 bg-blue-500 text-white'
                    : 'border-gray-300'
                }`}>
                  {selectedAnswer === index && (
                    <span className="text-xs font-bold">
                      {String.fromCharCode(65 + index)}
                    </span>
                  )}
                </div>
                <span className="font-medium">{String.fromCharCode(65 + index)}. {option}</span>
              </div>
            </div>
          ))}
        </div>
      </div>
      
      {showExplanation && (
        <div className={`p-4 rounded-lg mb-6 ${
          selectedAnswer === currentQuizQuestion.correctAnswer
            ? 'bg-green-50 border border-green-200'
            : 'bg-red-50 border border-red-200'
        }`}>
          <h4 className="font-semibold text-gray-800 mb-2">
            {selectedAnswer === currentQuizQuestion.correctAnswer ? 'Correct!' : 'Incorrect'}
          </h4>
          <p className="text-gray-700">{currentQuizQuestion.explanation}</p>
        </div>
      )}
      
      <div className="flex justify-between">
        <button
          onClick={showExplanation ? handleContinue : handleNextQuestion}
          disabled={selectedAnswer === null && !showExplanation}
          className={`px-6 py-2 rounded-lg font-medium ${
            selectedAnswer === null && !showExplanation
              ? 'bg-gray-300 text-gray-500 cursor-not-allowed'
              : 'bg-blue-600 text-white hover:bg-blue-700 transition-colors duration-200'
          }`}
        >
          {showExplanation 
            ? currentQuestion < quizQuestions.length - 1 
              ? 'Next Question' 
              : 'Finish Quiz'
            : 'Check Answer'}
        </button>
      </div>
    </div>
  );
};

export default Quiz;