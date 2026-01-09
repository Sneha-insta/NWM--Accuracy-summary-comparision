import warnings

warnings.filterwarnings("ignore")

import argparse
import json
import logging
import re
from time import sleep
import traceback
import os.path
from tqdm import tqdm
from aihub import AIHub
from aihub.models.query_result import QueryResult
from aihub.models.query_status_response import QueryStatusResponse
from aihub.models.run_query_response import RunQueryResponse
from dateutil.parser import parse as parse_date
import pandas as pd
import os
import certifi
os.environ['SSL_CERT_FILE'] = certifi.where()

DEV = False

SCHEMA = {
    'attrMobilityInterviewSummary': 'summary',
    'attrMobilityDemoSummary': 'summary',
    'attrMobilityClinicalSummary': 'summary',
    'attrBathingInterviewSummary': 'summary',
    'attrBathingDemoSummary': 'summary',
    'attrBathingClinicalSummary': 'summary',
    'attrDressingInterviewSummary': 'summary',
    'attrDressingDemoSummary': 'summary',
    'attrDressingClinicalSummary': 'summary',
    'attrToiletingInterviewSummary': 'summary',
    'attrToiletingDemoSummary': 'summary',
    'attrToiletingClinicalSummary': 'summary',
    'attrContinenceInterviewSummary': 'summary',
    'attrContinenceDemoSummary': 'summary',
    'attrContinenceClinicalSummary': 'summary',
    'attrTransferringInterviewSummary': 'summary',
    'attrTransferringDemoSummary': 'summary',
    'attrTransferringClinicalSummary': 'summary',
    'attrEatingInterviewSummary': 'summary',
    'attrEatingDemoSummary': 'summary',
    'attrEatingClinicalSummary': 'summary'
}

PROMPT_TEMPLATE = """
Compare the semantic similarity of the following two texts. Assign a float value between 0.0 and 1.0, where 1.0 indicates identical meaning and 0.0 indicates completely different meaning.

Ground Truth: 
```
{ground_truth}
```

Actual Text: 
```
{actual_text}
```

Return only the float value.
"""


class AIHubClient:
    def __init__(self):
        HOST_URL = 'https://aihub.instabase.com/api'
        TOKEN = '9F0EsFvb47dCFOWEcAOAzKgLCn0Qpc'
        ORG_ID = 'ib-internal'
        CONVERSE_ID = '019b9dbc-3c23-75cd-bed4-34b60ba261fa'
        
        self.client = AIHub(api_root=HOST_URL, api_key=TOKEN, ib_context=ORG_ID)
        self.source_app = { "type": "CONVERSE", "id": CONVERSE_ID }

    def prompt_converse(self, prompt: str) -> str:
        status: RunQueryResponse = self.client.queries.run(query=prompt, source_app=self.source_app)

        while True:
            answer: QueryStatusResponse = self.client.queries.status(query_id=status.query_id)

            if answer.status== "RUNNING":
                sleep(1)
            else:
                query_result: QueryResult = answer.results[0]
                return query_result.response


def compare_string_field(ground_truth: str, actual: str) -> float:
    return 1.0 if ground_truth == actual else 0.0


def compare_date_field(ground_truth: str, actual: str) -> float:
    # Check date only
    try:
        ground_truth_date = parse_date(ground_truth, dayfirst=False)
        actual_date = parse_date(actual, dayfirst=False)
    except ValueError:
        return 0.0

    ground_truth_date = ground_truth_date.strftime('%Y-%m-%d')
    actual_date = actual_date.strftime('%Y-%m-%d')

    return 1.0 if ground_truth_date == actual_date else 0.0


def compare_summary_field(ground_truth: str, actual: str, aihub_client: AIHubClient) -> float:
    prompt: str = PROMPT_TEMPLATE.format(ground_truth=ground_truth, actual_text=actual)
    response: str = aihub_client.prompt_converse(prompt)

    score = re.search(r'\d+\.\d+', response)

    if score:
        try:
            return float(score.group(0))
        except ValueError:
            logging.error(f"Error parsing score from response: {score.group(0)}")
            return 0.0
    else:
        logging.warning(f"No score found in response: {response}")
        return 0.0


def compare_list_field(ground_truth: str, actual: str) -> float:
    try:
        ground_truth = json.loads(ground_truth)
        actual = json.loads(actual)
    except Exception as e:
        logging.error(f"Error loading JSON: {e}")
        return 0.0

    score = 0.0
    for ground_truth_item in ground_truth:
        if ground_truth_item in actual:
            score += 1.0
            actual.remove(ground_truth_item)

    if score == 0:
        return 0.0
    elif len(ground_truth) == 0:
        return 1.0
    elif len(actual) == 0:
        return 0.0
    else:
        score_a = score / len(ground_truth)
        score_b = score / len(actual)

        if score_a > score_b:
            return score_b
        else:
            return score_a


GOLDEN_PATH = "/Users/snehavejju/Documents/Cursor/NWM_Summary Accuracy/ground_truth/dev-goldens.xlsx" #golden
ACTUAL_PATH = "/Users/snehavejju/Documents/Cursor/Run_excel.xlsx" #run
RESULT_BASE_PATH = "/Users/snehavejju/Documents/Cursor/NWM_Results" #output


def main(version=None):
    aihub_client = AIHubClient()
    
    # Construct result path based on version (now using xlsx for multiple sheets)
    if version:
        result_path = os.path.join(RESULT_BASE_PATH, f"result-{version}.xlsx")
    else:
        result_path = os.path.join(RESULT_BASE_PATH, "result.xlsx")

    golden_df = pd.read_excel(GOLDEN_PATH, sheet_name='Sheet1')
    actual_df = pd.read_excel(ACTUAL_PATH, sheet_name='BEA')

    # Legacy code for previous versions - skip if columns don't exist
    # if 'Treatment_Summary' not in actual_df.columns:
    #     actual_df['Treatment_Summary'] = actual_df['Medical_Records']

    golden_df.fillna('', inplace=True)
    actual_df.fillna('', inplace=True)

    # Filter actual_df to only include documents that exist in golden_df
    actual_df = actual_df[actual_df['file_and_record_id'].isin(golden_df['file_and_record_id'])].reset_index(drop=True)
    logging.info(f"Processing {len(actual_df)} documents from runs that have matching goldens")

    columns = ['filename']

    if DEV:
        for column, column_type in SCHEMA.items():
            if isinstance(column_type, str):
                columns += [f'{column}_ground_truth', f'{column}_actual', f'{column}']
            # elif isinstance(column_type, dict):
            #     for sub_column, sub_column_type in column_type.items():
            #         columns += [f'{column}.{sub_column}_ground_truth', f'{column}.{sub_column}_actual', f'{column}.{sub_column}']
    else:
        columns += list(SCHEMA.keys())
        # columns.remove('Treatment_Summary')  # Not in current schema

    result_df = pd.DataFrame(columns=columns)
    # Only process documents that are in the runs file
    result_df['filename'] = actual_df['file_and_record_id']

    # Create a DataFrame to store extracted and ground truth values
    values_columns = ['filename']
    for column, column_type in SCHEMA.items():
        if isinstance(column_type, str):
            values_columns += [f'{column}_ground_truth', f'{column}_extracted']
        elif isinstance(column_type, dict):
            # Add the raw JSON column first
            values_columns += [f'{column}_ground_truth', f'{column}_extracted']
            # Then add individual sub-columns
            for sub_column in column_type.keys():
                values_columns += [f'{column}.{sub_column}_ground_truth', f'{column}.{sub_column}_extracted']
    
    values_df = pd.DataFrame(columns=values_columns)
    values_df['filename'] = actual_df['file_and_record_id']

    with tqdm(total=len(actual_df)*(len(SCHEMA)+3), desc="Total Progress") as pbar:

        for index, actual_row in actual_df.iterrows():
            # Find matching row in golden_df using file_and_record_id
            file_record_id = actual_row['file_and_record_id']
            matching_golden_row = golden_df[golden_df['file_and_record_id'] == file_record_id]
            
            if matching_golden_row.empty:
                logging.warning(f"Warning: No matching golden found for file_and_record_id: {file_record_id}")
                continue
            
            # Get the first (and should be only) matching row
            ground_truth_row = matching_golden_row.iloc[0]
            
            for column, column_type in SCHEMA.items():
                try:
                    ground_truth_value = ground_truth_row[column]
                    actual_value = actual_row[column]

                    if isinstance(column_type, str):
                        # Store ground truth and extracted values
                        values_df.loc[index, f'{column}_ground_truth'] = ground_truth_value
                        values_df.loc[index, f'{column}_extracted'] = actual_value
                        
                        if DEV:
                            result_df.loc[index, f'{column}_ground_truth'] = ground_truth_value
                            result_df.loc[index, f'{column}_actual'] = actual_value

                        if column_type == 'string':
                            result_df.loc[index, f'{column}'] = compare_string_field(ground_truth_value, actual_value)
                            pbar.update(1)
                        elif column_type == 'summary':
                            result_df.loc[index, f'{column}'] = compare_summary_field(ground_truth_value, actual_value, aihub_client)
                            pbar.update(1)
                        elif column_type == 'date':
                            result_df.loc[index, f'{column}'] = compare_date_field(ground_truth_value, actual_value)
                            pbar.update(1)
                        elif column_type == 'list':
                            result_df.loc[index, f'{column}'] = compare_list_field(ground_truth_value, actual_value)
                            pbar.update(1)

                    # Only for Treatment_Summary where Service Start Date is the primary key
                    elif isinstance(column_type, dict):                     
                        sub_column_scores = {}
                        # Store raw JSON values for the values sheet
                        values_df.loc[index, f'{column}_ground_truth'] = ground_truth_row[column]
                        values_df.loc[index, f'{column}_extracted'] = actual_row[column]

                        try:
                            ground_truth_value = json.loads(ground_truth_value)
                            actual_value = json.loads(actual_value)

                            for sub_column in column_type.keys():
                                # Explicitly initialize all sub-columns to 0.0 to have all sub-columns in the result dataframe
                                sub_column_scores[sub_column] = 0.0
                            
                            # Store individual sub-column values (formatted as lists)
                            for sub_column in column_type.keys():
                                gt_values = [item.get(sub_column, '') for item in ground_truth_value]
                                ext_values = [item.get(sub_column, '') for item in actual_value]
                                values_df.loc[index, f'{column}.{sub_column}_ground_truth'] = json.dumps(gt_values)
                                values_df.loc[index, f'{column}.{sub_column}_extracted'] = json.dumps(ext_values)

                        except Exception as e:
                            logging.error(f"Error loading JSON for {file_record_id}.{column}: {e}\nTraceback: {traceback.format_exc()}")

                            for sub_column in column_type.keys():
                                result_df.loc[index, f'{column}.{sub_column}'] = 0.0
                                values_df.loc[index, f'{column}.{sub_column}_ground_truth'] = ''
                                values_df.loc[index, f'{column}.{sub_column}_extracted'] = ''
                                pbar.update(1)

                            continue

                        ground_truth_value = sorted(ground_truth_value, key=lambda x: (x['Service Start Date'], x['Service End Date']))

                        for idx, ground_truth_item in enumerate(ground_truth_value):
                            if idx >= len(actual_value):
                                break

                            actual_item = actual_value[idx]

                            # Assumption: Service Start Date is the primary key and is always same in the ground truth and actual and marks fail for entire row if not same
                            if compare_date_field(ground_truth_item['Service Start Date'], actual_item['Service Start Date']) == 1.0:   

                                for sub_column, sub_column_type in column_type.items():
                                    if sub_column_type == 'string':
                                        sub_column_scores[sub_column] += compare_string_field(ground_truth_item[sub_column], actual_item[sub_column])
                                    elif sub_column_type == 'summary':
                                        sub_column_scores[sub_column] += compare_summary_field(ground_truth_item[sub_column], actual_item[sub_column], aihub_client)
                                    elif sub_column_type == 'date':
                                        sub_column_scores[sub_column] += compare_date_field(ground_truth_item[sub_column], actual_item[sub_column])

                        for sub_column, sub_column_score in sub_column_scores.items():
                            if sub_column_score == 0:
                                pass
                            elif len(ground_truth_value) == 0:
                                sub_column_score = 1.0
                            elif len(actual_value) == 0:
                                sub_column_score = 0.0
                            else:
                                score_a = sub_column_score / len(ground_truth_value)
                                score_b = sub_column_score / len(actual_value)
                                if score_a > score_b:
                                    sub_column_score = score_b
                                else:
                                    sub_column_score = score_a

                            result_df.loc[index, f'{column}.{sub_column}'] = sub_column_score
                            pbar.update(1)

                except Exception as e:
                    logging.error(f"Error processing column {file_record_id}.{column}: {e}\nTraceback: {traceback.format_exc()}")
                    continue


    # Add a row for accuracy totals
    total_accuracy = []
    
    accuracy_row_idx = len(result_df)
    result_df.loc[accuracy_row_idx, 'filename'] = 'Accuracy'
    
    for column, column_type in SCHEMA.items():
        if isinstance(column_type, str):
            accuracy = result_df.loc[:, f'{column}'].mean()
            total_accuracy.append(accuracy)
            result_df.loc[accuracy_row_idx, f'{column}'] = f'{accuracy:.4f}'
            logging.info(f"Accuracy for {column}: {accuracy * 100:.2f}%")

        elif isinstance(column_type, dict):
            for sub_column, sub_column_type in column_type.items():
                accuracy = result_df.loc[:, f'{column}.{sub_column}'].mean()
                total_accuracy.append(accuracy)
                result_df.loc[accuracy_row_idx, f'{column}.{sub_column}'] = f'{accuracy:.4f}'
                logging.info(f"Accuracy for {column}.{sub_column}: {accuracy * 100:.2f}%")

    logging.info(f"Total accuracy: {sum(total_accuracy) / len(total_accuracy) * 100:.2f}%")
    
    # Save to Excel with multiple sheets
    with pd.ExcelWriter(result_path, engine='openpyxl') as writer:
        result_df.to_excel(writer, sheet_name='Scores', index=False)
        values_df.to_excel(writer, sheet_name='Values', index=False)
    
    print(f"Total accuracy: {sum(total_accuracy) / len(total_accuracy) * 100:.2f}%")
    print(f"Results saved to {result_path}")


def test_summary():
    aihub_client = AIHubClient()
    ground_truth = "The patient is a 50-year-old male with a history of hypertension and type 2 diabetes. The patient is currently taking metformin 1000 mg once daily and glipizide 5 mg once daily. The patient is also taking aspirin 81 mg once daily for prevention of stroke and heart attack. The patient is currently being treated for a left knee arthroscopy."
    actual = "A 50-year-old male patient, who has a history of hypertension, is currently undergoing treatment for a left knee arthroscopy. His daily medication regimen includes 1000 mg of metformin and 5 mg of glipizide, both taken once a day. Additionally, he takes 81 mg of aspirin daily as a preventative measure against stroke and heart attack."
    print(compare_summary_field(ground_truth, actual, aihub_client))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare ground truth with actual results')
    parser.add_argument('--dev', action='store_true', help='Enable dev mode')
    parser.add_argument('--version', type=str, help='Version number (e.g., x.x) to append to result filename')
    args = parser.parse_args()
    
    DEV = args.dev
    
    logging.basicConfig(level=logging.INFO, filename='logs.log')
    main(version=args.version)
    # test_summary()
