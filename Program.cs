using Microsoft.ML;
using Microsoft.ML.Data;

namespace AmazonReviewSentiment
{
    // CLASS 1: Matches your CSV columns (sentiment, title, review_text)
    public class AmazonReviewData
    {
        [LoadColumn(0)] public float Sentiment; // This contains 1 or 2
        [LoadColumn(2)] public string? ReviewText; // Skip Index 1 (title)
    }

    // CLASS 2: Helper for the Boolean conversion
    public class AmazonReviewLabel
    {
        public bool Label;
    }

    // CLASS 3: The Prediction output
    public class AmazonReviewPrediction
    {
        [ColumnName("PredictedLabel")]
        public bool Prediction { get; set; }
        public float Probability { get; set; }
        public float Score { get; set; }
    }

    class Program
    {
        // Define file paths
        static readonly string _trainDataPath = Path.Combine(Environment.CurrentDirectory, "Data", "train.csv");
        static readonly string _testDataPath = Path.Combine(Environment.CurrentDirectory, "Data", "test.csv");

        static void Main(string[] args)
        {
            MLContext mlContext = new MLContext();

            // STEP 1: Load the training and testing data
            Console.WriteLine("Loading Data...");
            IDataView trainData = mlContext.Data.LoadFromTextFile<AmazonReviewData>(_trainDataPath, hasHeader: true, separatorChar: ',', allowQuoting: true);
            IDataView testData = mlContext.Data.LoadFromTextFile<AmazonReviewData>(_testDataPath, hasHeader: true, separatorChar: ',', allowQuoting: true);

            // STEP 2 & 3: Build and Train the model
            // We convert sentiment 2 to 'True' (Positive) and 1 to 'False' (Negative)
            var pipeline = mlContext.Transforms.Text.FeaturizeText(outputColumnName: "Features", inputColumnName: nameof(AmazonReviewData.ReviewText))
                .Append(mlContext.Transforms.CustomMapping<AmazonReviewData, AmazonReviewLabel>(
                    (input, output) => output.Label = input.Sentiment == 2, "SentimentMapping"))
                .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(labelColumnName: "Label", featureColumnName: "Features"));

            Console.WriteLine("Training Model (Binary Classification)...");
            var model = pipeline.Fit(trainData);

            // STEP 4: Test and Evaluate the model
            Console.WriteLine("Evaluating Model Accuracy...");
            var predictions = model.Transform(testData);
            var metrics = mlContext.BinaryClassification.Evaluate(predictions, labelColumnName: "Label");

            // STEP 5: Output Results
            Console.WriteLine("\n================= ANALYSIS RESULTS =================");
            Console.WriteLine($"Percentage Correctly Classified (Accuracy): {metrics.Accuracy:P2}");
            Console.WriteLine($"Model Quality (F1 Score): {metrics.F1Score:P2}");
            Console.WriteLine("====================================================\n");

            // Classify specific example reviews
            Console.WriteLine("Sample Classifications:");
            Predict(mlContext, model, "This iron is amazing! It makes sewing so much easier. A great investment.");
            Predict(mlContext, model, "I am disappointed. The product caused a reaction and I am hesitant to use it again.");

            Console.WriteLine("\nProcess Complete. Press any key to exit.");
            Console.ReadKey();
        }

        public static void Predict(MLContext mlContext, ITransformer model, string text)
        {
            var engine = mlContext.Model.CreatePredictionEngine<AmazonReviewData, AmazonReviewPrediction>(model);
            var result = engine.Predict(new AmazonReviewData { ReviewText = text });

            string sentimentResult = result.Prediction ? "POSITIVE" : "NEGATIVE";
            Console.WriteLine($"Review: {text}");
            Console.WriteLine($"Classification: {sentimentResult} | Confidence: {result.Probability:P2}\n");
        }
    }
}