# Define a function to export a formatted confusion matrix workbook to Excel
def export_confusion_matrix_excel(cm, class_values, class_labels, output_path):
    """
    Export a formatted confusion matrix Excel workbook with three sheets:
    1. 'Class Accuracy': per-class recall, precision, F1-score, macro average,
       and overall accuracy.
    2. 'Confusion Matrix': raw counts with row/column totals, producer's accuracy,
       user's accuracy, and overall accuracy formulas.
    3. 'Row-Normalized (%)': observed-class percentages highlighting omission errors.

    Parameters
    ----------
    cm : array-like of shape (n_classes, n_classes)
        Confusion matrix with observed classes on rows and predicted classes on columns.
    class_values : sequence of int
        Ordered integer class values matching the rows and columns of `cm`.
    class_labels : dict[int, str]
        Dictionary mapping integer class values to descriptive string labels.
    output_path : str or os.PathLike
        Destination file path for the output .xlsx workbook.
    """

    # Import packages
    import numpy as np
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    # Convert confusion matrix to numpy array and standardize class values as integers
    cm = np.asarray(cm)
    class_values = [int(v) for v in class_values]
    n_classes = len(class_values)

    # Validate that at least one class is provided and matrix dimensions match class count
    if n_classes == 0:
        raise ValueError('class_values must contain at least one class.')
    if cm.shape != (n_classes, n_classes):
        raise ValueError(
            f'Confusion matrix shape {cm.shape} does not match '
            f'len(class_values)={n_classes}.'
        )

    # Initialize a new Excel workbook
    wb = openpyxl.Workbook()

    # Define shared cell background fills for headers, diagonals, totals, and accuracy highlights
    header_fill = PatternFill(start_color='1E4D5C', end_color='1E4D5C', fill_type='solid')
    sub_fill = PatternFill(start_color='2E6B7E', end_color='2E6B7E', fill_type='solid')
    diag_fill = PatternFill(start_color='D9EFE7', end_color='D9EFE7', fill_type='solid')
    total_fill = PatternFill(start_color='E8EFF2', end_color='E8EFF2', fill_type='solid')
    acc_fill = PatternFill(start_color='F4F7F9', end_color='F4F7F9', fill_type='solid')
    overall_fill = PatternFill(start_color='D6E6EE', end_color='D6E6EE', fill_type='solid')

    # Define shared font styles for headers, body cells, diagonal matches, and overall accuracy
    header_font = Font(name='Calibri', size=10, bold=True, color='FFFFFF')
    bold_font = Font(name='Calibri', size=10, bold=True, color='1F2933')
    body_font = Font(name='Calibri', size=10, color='1F2933')
    diag_font = Font(name='Calibri', size=10, bold=True, color='14533D')
    overall_font = Font(name='Calibri', size=11, bold=True, color='163A46')

    # Define thin standard cell borders and medium top borders for summary rows
    thin_side = Side(border_style='thin', color='CFD8DC')
    med_side = Side(border_style='medium', color='1E4D5C')
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    total_border = Border(left=thin_side, right=thin_side, top=med_side, bottom=thin_side)

    # Resolve class labels and format observed row display names (falling back to generic labels if missing)
    label_lookup = {int(k): str(v) for k, v in (class_labels or {}).items()}
    resolved_labels = {val: label_lookup.get(val, f'Class {val}') for val in class_values}
    obs_names = {
        val: f'{val}: {label_lookup[val]}' if val in label_lookup else str(val)
        for val in class_values
    }

    # Calculate dynamic display widths based on the longest class names and integer values
    max_obs_len = max((len(obs_names[val]) for val in class_values), default=20)
    max_lbl_len = max((len(resolved_labels[val]) for val in class_values), default=20)
    max_val_len = max((len(str(val)) for val in class_values), default=4)
    pred_col_width = max(11, max_val_len + 4)

    # Define shared sheet name and cross-sheet formula reference for the confusion matrix
    cm_sheet_name = 'Confusion Matrix'
    cm_sheet_ref = f"'{cm_sheet_name}'"

    # Define shared column indices for Confusion Matrix and Row-Normalized (%) sheets
    first_pred_col = 2
    last_pred_col = first_pred_col + n_classes - 1
    total_col = last_pred_col + 1
    prod_col = last_pred_col + 2

    # Define shared row indices for banners, headers, class data, totals, and accuracy rows
    banner_row = 1
    header_row = 2
    first_data_row = 3
    last_data_row = first_data_row + n_classes - 1
    total_row = last_data_row + 1
    user_row = last_data_row + 2

    # Convert key column indices to Excel column letters for formula references
    first_pred_letter = get_column_letter(first_pred_col)
    last_pred_letter = get_column_letter(last_pred_col)
    total_col_letter = get_column_letter(total_col)
    prod_col_letter = get_column_letter(prod_col)

    # --- Sheet 1: Per-Class Accuracy Summary ---
    # Rename the default active worksheet for the per-class accuracy summary
    ws_acc = wb.active
    ws_acc.title = 'Class Accuracy'

    # Define headers and dynamic column widths for the accuracy summary table
    acc_headers = [
        'Value', 'Class',
        "Producer's Acc. (Recall)", "User's Acc. (Precision)", 'F1-Score'
    ]
    acc_widths = [max(8, max_val_len + 4), max(24, max_lbl_len + 3), 24, 24, 12]

    # Write and format header cells and apply column widths
    for col_idx, (h_text, width) in enumerate(zip(acc_headers, acc_widths), start=1):
        c = ws_acc.cell(row=1, column=col_idx, value=h_text)
        c.font = header_font
        c.fill = header_fill
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        c.border = cell_border
        ws_acc.column_dimensions[get_column_letter(col_idx)].width = width
    ws_acc.row_dimensions[1].height = 28

    # Populate per-class rows linking recall and precision from the confusion matrix and calculating F1-score
    acc_first_row = 2
    for i, val in enumerate(class_values):
        # Compute target row index and corresponding coordinates on the confusion matrix sheet
        r = acc_first_row + i
        cm_r = first_data_row + i
        cm_c_letter = get_column_letter(first_pred_col + i)

        # Assemble class identifiers and Excel formulas for recall, precision, and F1-score
        vals = [
            val,
            resolved_labels[val],
            f'={cm_sheet_ref}!{prod_col_letter}{cm_r}',
            f'={cm_sheet_ref}!{cm_c_letter}{user_row}',
            f'=IF((C{r}+D{r})>0,2*C{r}*D{r}/(C{r}+D{r}),0)'
        ]

        # Write cell values and apply column-specific alignment, font, and percentage formatting
        for col_idx, v in enumerate(vals, start=1):
            c = ws_acc.cell(row=r, column=col_idx, value=v)
            c.font = bold_font if col_idx == 1 else body_font
            c.border = cell_border
            if col_idx == 1:
                c.alignment = Alignment(horizontal='center', vertical='center')
            elif col_idx == 2:
                c.alignment = Alignment(horizontal='left', vertical='center')
            else:
                c.alignment = Alignment(horizontal='right', vertical='center')
                c.number_format = '0.0%'
        ws_acc.row_dimensions[r].height = 20

    # Add macro average summary row averaging recall, precision, and F1-score across all classes
    last_acc_r = acc_first_row + n_classes - 1
    macro_r = last_acc_r + 1
    ws_acc.merge_cells(start_row=macro_r, start_column=1, end_row=macro_r, end_column=2)
    ws_acc.cell(row=macro_r, column=1, value='Macro Average')
    ws_acc.cell(row=macro_r, column=3, value=f'=AVERAGE(C{acc_first_row}:C{last_acc_r})')
    ws_acc.cell(row=macro_r, column=4, value=f'=AVERAGE(D{acc_first_row}:D{last_acc_r})')
    ws_acc.cell(row=macro_r, column=5, value=f'=AVERAGE(E{acc_first_row}:E{last_acc_r})')

    # Apply summary row styling, top separator border, and percentage formatting to the macro average row
    for col_idx in range(1, 6):
        c = ws_acc.cell(row=macro_r, column=col_idx)
        c.font = bold_font
        c.fill = total_fill
        c.border = total_border
        c.alignment = Alignment(horizontal='right', vertical='center')
        if col_idx >= 3:
            c.number_format = '0.0%'
    ws_acc.row_dimensions[macro_r].height = 22

    # Add overall accuracy row linked directly to the confusion matrix overall accuracy cell
    oa_r = macro_r + 1
    ws_acc.merge_cells(start_row=oa_r, start_column=1, end_row=oa_r, end_column=2)
    ws_acc.cell(row=oa_r, column=1, value='Overall Accuracy')
    ws_acc.cell(row=oa_r, column=3, value=f'={cm_sheet_ref}!{prod_col_letter}{user_row}')

    # Apply overall accuracy highlight styling, alignment, and percentage formatting
    for col_idx in range(1, 6):
        c = ws_acc.cell(row=oa_r, column=col_idx)
        c.font = overall_font if col_idx == 3 else bold_font
        c.fill = overall_fill
        c.border = cell_border
    ws_acc.cell(row=oa_r, column=1).alignment = Alignment(horizontal='right', vertical='center')
    ws_acc.cell(row=oa_r, column=3).alignment = Alignment(horizontal='right', vertical='center')
    ws_acc.cell(row=oa_r, column=3).number_format = '0.0%'
    ws_acc.row_dimensions[oa_r].height = 22

    # Freeze the header row so column labels remain visible while scrolling
    ws_acc.freeze_panes = 'A2'

    # --- Sheet 2: Confusion Matrix (Counts) ---
    # Create the confusion matrix counts worksheet
    ws_cm = wb.create_sheet(title=cm_sheet_name)

    # Merge and format the top banner spanning all predicted class columns
    if n_classes > 1:
        ws_cm.merge_cells(start_row=banner_row, start_column=first_pred_col,
                          end_row=banner_row, end_column=last_pred_col)
    banner_cell = ws_cm.cell(row=banner_row, column=first_pred_col, value='Predicted Class')
    banner_cell.font = header_font
    banner_cell.fill = header_fill
    banner_cell.alignment = Alignment(horizontal='center', vertical='center')
    ws_cm.row_dimensions[banner_row].height = 22

    # Write and format the top-left observed class header cell
    corner_cell = ws_cm.cell(row=header_row, column=1, value='Observed Class')
    corner_cell.font = header_font
    corner_cell.fill = header_fill
    corner_cell.alignment = Alignment(horizontal='left', vertical='center')
    corner_cell.border = cell_border

    # Write and format predicted class value headers across matrix columns
    for j, val in enumerate(class_values):
        c = ws_cm.cell(row=header_row, column=first_pred_col + j, value=val)
        c.font = header_font
        c.fill = sub_fill
        c.alignment = Alignment(horizontal='center', vertical='center')
        c.border = cell_border

    # Write and format the observed total and producer's accuracy column headers
    for col_idx, hdr_text in [(total_col, 'Observed Total'), (prod_col, "Producer's Accuracy")]:
        c = ws_cm.cell(row=header_row, column=col_idx, value=hdr_text)
        c.font = header_font
        c.fill = header_fill
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        c.border = cell_border
    ws_cm.row_dimensions[header_row].height = 28

    # Initialize list to track diagonal cell references for summing correctly classified samples
    diag_refs = []

    # Populate each observed class row with raw counts, row total formula, and producer's accuracy
    for i, val in enumerate(class_values):
        # Write and format the observed class row label
        r = first_data_row + i
        c_lbl = ws_cm.cell(row=r, column=1, value=obs_names[val])
        c_lbl.font = bold_font
        c_lbl.fill = acc_fill
        c_lbl.alignment = Alignment(horizontal='left', vertical='center')
        c_lbl.border = cell_border

        # Write confusion matrix counts and highlight diagonal cells representing correct predictions
        for j in range(n_classes):
            col_idx = first_pred_col + j
            val_cell = ws_cm.cell(row=r, column=col_idx, value=int(cm[i, j]))
            val_cell.number_format = '#,##0'
            val_cell.alignment = Alignment(horizontal='right', vertical='center')
            val_cell.border = cell_border
            if i == j:
                val_cell.fill = diag_fill
                val_cell.font = diag_font
                diag_refs.append(f'{get_column_letter(col_idx)}{r}')
            else:
                val_cell.font = body_font

        # Add row total formula summing all predicted counts for the current observed class
        c_rtot = ws_cm.cell(
            row=r, column=total_col,
            value=f'=SUM({first_pred_letter}{r}:{last_pred_letter}{r})'
        )
        c_rtot.font = bold_font
        c_rtot.fill = total_fill
        c_rtot.number_format = '#,##0'
        c_rtot.alignment = Alignment(horizontal='right', vertical='center')
        c_rtot.border = cell_border

        # Add producer's accuracy (recall) formula with zero-division protection
        diag_col_letter = get_column_letter(first_pred_col + i)
        c_prod = ws_cm.cell(
            row=r, column=prod_col,
            value=f'=IF({total_col_letter}{r}>0,{diag_col_letter}{r}/{total_col_letter}{r},0)'
        )
        c_prod.font = bold_font
        c_prod.fill = acc_fill
        c_prod.number_format = '0.0%'
        c_prod.alignment = Alignment(horizontal='right', vertical='center')
        c_prod.border = cell_border
        ws_cm.row_dimensions[r].height = 20

    # Write and format the predicted totals row label
    c_ctot_lbl = ws_cm.cell(row=total_row, column=1, value='Predicted Total')
    c_ctot_lbl.font = bold_font
    c_ctot_lbl.fill = total_fill
    c_ctot_lbl.alignment = Alignment(horizontal='left', vertical='center')
    c_ctot_lbl.border = total_border

    # Add column total formulas summing predicted counts for each class
    for j in range(n_classes):
        col_idx = first_pred_col + j
        col_letter = get_column_letter(col_idx)
        c = ws_cm.cell(
            row=total_row, column=col_idx,
            value=f'=SUM({col_letter}{first_data_row}:{col_letter}{last_data_row})'
        )
        c.font = bold_font
        c.fill = total_fill
        c.number_format = '#,##0'
        c.alignment = Alignment(horizontal='right', vertical='center')
        c.border = total_border

    # Add grand total formula summing all observed totals across the matrix
    c_gtot = ws_cm.cell(
        row=total_row, column=total_col,
        value=f'=SUM({total_col_letter}{first_data_row}:{total_col_letter}{last_data_row})'
    )
    c_gtot.font = bold_font
    c_gtot.fill = total_fill
    c_gtot.number_format = '#,##0'
    c_gtot.alignment = Alignment(horizontal='right', vertical='center')
    c_gtot.border = total_border

    # Add overall accuracy header label cell at the end of the totals row
    c_oa_lbl = ws_cm.cell(row=total_row, column=prod_col, value='Overall Accuracy')
    c_oa_lbl.font = bold_font
    c_oa_lbl.fill = overall_fill
    c_oa_lbl.alignment = Alignment(horizontal='center', vertical='center')
    c_oa_lbl.border = total_border
    ws_cm.row_dimensions[total_row].height = 22

    # Write and format the user's accuracy row label
    c_u_lbl = ws_cm.cell(row=user_row, column=1, value="User's Accuracy")
    c_u_lbl.font = bold_font
    c_u_lbl.fill = acc_fill
    c_u_lbl.alignment = Alignment(horizontal='left', vertical='center')
    c_u_lbl.border = cell_border

    # Add user's accuracy (precision) formula for each predicted class with zero-division protection
    for j in range(n_classes):
        col_idx = first_pred_col + j
        col_letter = get_column_letter(col_idx)
        diag_row = first_data_row + j
        c = ws_cm.cell(
            row=user_row, column=col_idx,
            value=f'=IF({col_letter}{total_row}>0,{col_letter}{diag_row}/{col_letter}{total_row},0)'
        )
        c.font = bold_font
        c.fill = acc_fill
        c.number_format = '0.0%'
        c.alignment = Alignment(horizontal='right', vertical='center')
        c.border = cell_border

    # Sum all diagonal cell references to calculate total correctly classified samples
    diag_sum_expr = '+'.join(diag_refs) if diag_refs else '0'
    c_corr = ws_cm.cell(row=user_row, column=total_col, value=f'={diag_sum_expr}')
    c_corr.font = bold_font
    c_corr.fill = overall_fill
    c_corr.number_format = '#,##0'
    c_corr.alignment = Alignment(horizontal='right', vertical='center')
    c_corr.border = cell_border

    # Add overall accuracy formula dividing total correct samples by the grand total
    c_oa = ws_cm.cell(
        row=user_row, column=prod_col,
        value=f'=IF({total_col_letter}{total_row}>0,{total_col_letter}{user_row}/{total_col_letter}{total_row},0)'
    )
    c_oa.font = overall_font
    c_oa.fill = overall_fill
    c_oa.number_format = '0.0%'
    c_oa.alignment = Alignment(horizontal='right', vertical='center')
    c_oa.border = cell_border
    ws_cm.row_dimensions[user_row].height = 22

    # Set column widths and freeze observed class labels and headers for scrolling
    ws_cm.column_dimensions['A'].width = max(24, max_obs_len + 3)
    for col_idx in range(first_pred_col, last_pred_col + 1):
        ws_cm.column_dimensions[get_column_letter(col_idx)].width = pred_col_width
    ws_cm.column_dimensions[total_col_letter].width = 15
    ws_cm.column_dimensions[prod_col_letter].width = 18
    ws_cm.freeze_panes = 'B3'

    # --- Sheet 3: Row-Normalized (%) ---
    # Create the row-normalized percentage worksheet highlighting omission errors
    ws_pct = wb.create_sheet(title='Row-Normalized (%)')

    # Merge and format the top banner spanning all predicted percentage columns
    if n_classes > 1:
        ws_pct.merge_cells(start_row=banner_row, start_column=first_pred_col,
                           end_row=banner_row, end_column=last_pred_col)
    b2 = ws_pct.cell(row=banner_row, column=first_pred_col, value='Predicted Class (%)')
    b2.font = header_font
    b2.fill = header_fill
    b2.alignment = Alignment(horizontal='center', vertical='center')
    ws_pct.row_dimensions[banner_row].height = 22

    # Write and format the top-left observed class header cell
    h2 = ws_pct.cell(row=header_row, column=1, value='Observed Class')
    h2.font = header_font
    h2.fill = header_fill
    h2.alignment = Alignment(horizontal='left', vertical='center')
    h2.border = cell_border

    # Write and format predicted class value headers across columns
    for j, val in enumerate(class_values):
        c = ws_pct.cell(row=header_row, column=first_pred_col + j, value=val)
        c.font = header_font
        c.fill = sub_fill
        c.alignment = Alignment(horizontal='center', vertical='center')
        c.border = cell_border

    # Write and format the row total column header
    c_sum_hdr = ws_pct.cell(row=header_row, column=total_col, value='Row Total')
    c_sum_hdr.font = header_font
    c_sum_hdr.fill = header_fill
    c_sum_hdr.alignment = Alignment(horizontal='center', vertical='center')
    c_sum_hdr.border = cell_border
    ws_pct.row_dimensions[header_row].height = 26

    # Populate each observed class row with percentage formulas referencing the confusion matrix counts sheet
    for i, val in enumerate(class_values):
        # Write and format the observed class row label
        r = first_data_row + i
        c_lbl = ws_pct.cell(row=r, column=1, value=obs_names[val])
        c_lbl.font = bold_font
        c_lbl.fill = acc_fill
        c_lbl.alignment = Alignment(horizontal='left', vertical='center')
        c_lbl.border = cell_border

        # Divide each confusion count by its observed row total with zero-division protection and highlight the diagonal
        for j in range(n_classes):
            col_idx = first_pred_col + j
            col_letter = get_column_letter(col_idx)
            c = ws_pct.cell(
                row=r, column=col_idx,
                value=f'=IF({cm_sheet_ref}!${total_col_letter}{r}>0,{cm_sheet_ref}!{col_letter}{r}/{cm_sheet_ref}!${total_col_letter}{r},0)'
            )
            c.number_format = '0.0%'
            c.alignment = Alignment(horizontal='right', vertical='center')
            c.border = cell_border
            if i == j:
                c.fill = diag_fill
                c.font = diag_font
            else:
                c.font = body_font

        # Add row total formula summing row-normalized percentages to verify 100% total
        c_rtot = ws_pct.cell(
            row=r, column=total_col,
            value=f'=SUM({first_pred_letter}{r}:{last_pred_letter}{r})'
        )
        c_rtot.font = bold_font
        c_rtot.fill = total_fill
        c_rtot.number_format = '0.0%'
        c_rtot.alignment = Alignment(horizontal='right', vertical='center')
        c_rtot.border = cell_border
        ws_pct.row_dimensions[r].height = 20

    # Set column widths and freeze observed class labels and headers for scrolling
    ws_pct.column_dimensions['A'].width = max(24, max_obs_len + 3)
    for col_idx in range(first_pred_col, last_pred_col + 1):
        ws_pct.column_dimensions[get_column_letter(col_idx)].width = pred_col_width
    ws_pct.column_dimensions[total_col_letter].width = 13
    ws_pct.freeze_panes = 'B3'

    # Save formatted workbook to the output path
    wb.save(output_path)
